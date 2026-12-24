"use client";
import { useEffect, useState } from "react";
import { Guard, post, useLive } from "../lib";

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

export default function Page() {
  return <Guard role="admin"><Admin /></Guard>;
}
