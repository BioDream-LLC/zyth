"use client";
import { useState } from "react";
import { Guard, Field, useLive } from "./lib";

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

export default function Page() {
  return <Guard><NoteList /></Guard>;
}
