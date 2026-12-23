// The team notes app (examples/webapp) in React 19, for comparison with app.zyth: the same
// routes, sign-in, form rules, live list, admin table and accessible names, against the same
// Zyth server (server.zyth). Bundled with esbuild (build.sh). Written by hand, as a React
// developer would without a component library: what zyth.web.ui gives (sign-in parts, forms
// from types, live queries, DataTable, toasts) is written out here.
import { StrictMode, useEffect, useState, useCallback, useRef } from "react";
import { createRoot } from "react-dom/client";

// ---- the server: CSRF token, JSON calls, the live list
let csrf = null;
const session = async () => {
  const j = await (await fetch("/api/_session", { headers: { accept: "application/json" } })).json();
  csrf = j.csrf;
  return j.user;
};
const post = async (path, body) => {
  if (csrf === null) await session();
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json", accept: "application/json", "x-csrf-token": csrf ?? "" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j.error ?? `the server answered ${r.status}`), { fields: j.fields ?? {} });
  return j;
};
function useLive(path) {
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
// ---- routing (history)
function usePath() {
  const [path, setPath] = useState(location.pathname);
  useEffect(() => { const f = () => setPath(location.pathname); addEventListener("popstate", f); return () => removeEventListener("popstate", f); }, []);
  return path;
}
const go = (to) => { history.pushState(null, "", to); dispatchEvent(new PopStateEvent("popstate")); };
const Link = ({ to, children }) => <a href={to} onClick={(e) => { e.preventDefault(); go(to); }}>{children}</a>;
// ---- toasts
let toastSet = null;
const toast = (t) => toastSet && toastSet((l) => [...l, { id: Math.random(), t }]);
function Toasts() {
  const [list, setList] = useState([]);
  toastSet = setList;
  useEffect(() => { if (list.length) { const k = setTimeout(() => setList((l) => l.slice(1)), 5000); return () => clearTimeout(k); } }, [list]);
  return <div role="status" aria-live="polite" className="toasts">{list.map((x) => <div key={x.id}>{x.t}</div>)}</div>;
}
// ---- sign-in
function Field({ id, label, type = "text", value, onChange, error, autoComplete }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input id={id} type={type} value={value} autoComplete={autoComplete} aria-invalid={error ? "true" : undefined} aria-describedby={error ? `${id}-e` : undefined} onChange={(e) => onChange(e.target.value)} />
      <span id={`${id}-e`} className="error">{error ?? ""}</span>
    </div>
  );
}
function AuthForm({ title, path, fields, submit, onDone }) {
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
function Guard({ user, setUser, role, children }) {
  if (user === undefined) return null;
  if (user === null)
    return (
      <>
        <AuthForm title="Sign in" path="/auth/password/signin" submit="Sign in" fields={[["email", "Email", "email", "username"], ["password", "Password", "password", "current-password"]]} onDone={async () => setUser(await session())} />
        <p><Link to="/signup">Make an account</Link></p>
      </>
    );
  if (role && !user.roles.includes(role)) return <p role="alert">This needs the role "{role}".</p>;
  return children;
}
// ---- the pages
function NoteList() {
  const notes = useLive("/api/notes");
  const [q, setQ] = useState("");
  if (notes === null) return <p className="count">loading</p>;
  const shown = notes.filter((n) => q === "" || n.title.toLowerCase().includes(q.toLowerCase()));
  return (
    <div>
      <Field id="search" label="Search" value={q} onChange={setQ} />
      <p className="count">{notes.length} notes</p>
      <ul className="notes">
        {shown.map((n) => (
          <li key={n.id}>
            <h2>{n.title}</h2>
            <p>{n.body}</p>
            <span className="meta">{n.tag} · {n.author}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
const RULES = { title: (s) => (s.length === 0 ? "required" : s.length < 2 ? "at least 2 characters" : s.length > 80 ? "at most 80 characters" : ""), body: (s) => (s.length === 0 ? "required" : s.length > 2000 ? "at most 2000 characters" : ""), tag: (s) => (s.length === 0 ? "required" : "") };
function NewNoteForm() {
  const [n, setN] = useState({ title: "", body: "", tag: "general" });
  const [touched, setTouched] = useState({});
  const [server, setServer] = useState({});
  const [err, setErr] = useState("");
  const errs = Object.fromEntries(Object.entries(RULES).map(([k, f]) => [k, touched[k] ? f(n[k]) || server[k] : server[k]]));
  const set = (k) => (v) => { setN({ ...n, [k]: v }); setTouched({ ...touched, [k]: true }); setServer({ ...server, [k]: undefined }); };
  const submit = async (e) => {
    e.preventDefault();
    setTouched({ title: true, body: true, tag: true });
    const bad = Object.keys(RULES).find((k) => RULES[k](n[k]));
    if (bad) { document.getElementById(`f-${bad}`).focus(); return; }
    try { const id = await post("/api/add_note", { n }); setErr(""); toast(`Saved note ${id}`); } catch (x) { setServer(x.fields); setErr(x.message); }
  };
  return (
    <form onSubmit={submit} noValidate>
      <Field id="f-title" label="Title" value={n.title} error={errs.title} onChange={set("title")} />
      <Field id="f-body" label="Body" value={n.body} error={errs.body} onChange={set("body")} />
      <Field id="f-tag" label="Tag" value={n.tag} error={errs.tag} onChange={set("tag")} />
      <p role="alert">{err}</p>
      <button type="submit">Save</button>
    </form>
  );
}
function Admin() {
  const notes = useLive("/api/notes");
  const [r, setR] = useState(null);
  const [sort, setSort] = useState(null);
  useEffect(() => { post("/api/report", {}).then(setR).catch(() => {}); }, []);
  const rows = notes === null ? [] : sort === null ? notes : [...notes].sort((a, b) => sort.dir * String(a[sort.k]).localeCompare(String(b[sort.k]), undefined, { numeric: true }));
  const cols = [["id", "#"], ["title", "Title"], ["tag", "Tag"], ["author", "Author"]];
  return (
    <div>
      {r && <p className="report">{r.notes} notes by {r.authors} authors</p>}
      <table>
        <caption>All notes</caption>
        <thead><tr>{cols.map(([k, l]) => <th key={k} scope="col" aria-sort={sort?.k === k ? (sort.dir > 0 ? "ascending" : "descending") : "none"}><button type="button" onClick={() => setSort({ k, dir: sort?.k === k ? -sort.dir : 1 })}>{l}</button></th>)}</tr></thead>
        <tbody>{rows.map((n) => <tr key={n.id}>{cols.map(([k]) => <td key={k}>{String(n[k])}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}
function App() {
  const path = usePath();
  const [user, setUser] = useState(undefined);
  useEffect(() => { session().then(setUser, () => setUser(null)); }, []);
  const out = async () => { await post("/api/_signout", {}); setUser(await session()); };
  let page;
  if (path === "/signup") page = <AuthForm title="Make an account" path="/auth/password/signup" submit="Make account" fields={[["name", "Name", "text", "name"], ["email", "Email", "email", "email"], ["password", "Password", "password", "new-password"]]} onDone={async () => { setUser(await session()); go("/"); }} />;
  else if (path === "/new") page = <Guard user={user} setUser={setUser}><NewNoteForm /></Guard>;
  else if (path === "/admin") page = <Guard user={user} setUser={setUser} role="admin"><Admin /></Guard>;
  else page = <Guard user={user} setUser={setUser}><NoteList /></Guard>;
  return (
    <div className="app">
      <header>
        <h1>Team notes</h1>
        <nav><Link to="/">Notes</Link> <Link to="/new">New</Link> <Link to="/admin">Admin</Link></nav>
        {user && <><span className="who">{user.name}</span><button type="button" onClick={out}>Sign out</button></>}
      </header>
      <main>{page}</main>
      <Toasts />
    </div>
  );
}
createRoot(document.getElementById("app")).render(<StrictMode><App /></StrictMode>);
