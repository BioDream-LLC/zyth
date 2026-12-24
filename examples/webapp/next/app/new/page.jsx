"use client";
import { useState } from "react";
import { Guard, Field, post, useApp } from "../lib";

const RULES = { title: (s) => (s.length === 0 ? "required" : s.length < 2 ? "at least 2 characters" : s.length > 80 ? "at most 80 characters" : ""), body: (s) => (s.length === 0 ? "required" : s.length > 2000 ? "at most 2000 characters" : ""), tag: (s) => (s.length === 0 ? "required" : "") };

function NewNoteForm() {
  const { toast } = useApp();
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

export default function Page() {
  return <Guard><NewNoteForm /></Guard>;
}
