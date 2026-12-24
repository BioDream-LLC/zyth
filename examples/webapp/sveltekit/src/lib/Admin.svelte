<script>
  import { live, post } from "./app.svelte.js";
  let notes = $state.raw(null);
  let r = $state(null);
  let sort = $state(null);
  $effect(() => live("/api/notes", (rows) => (notes = rows)));
  $effect(() => { post("/api/report", {}).then((x) => (r = x)).catch(() => {}); });
  const rows = $derived(notes === null ? [] : sort === null ? notes : [...notes].sort((a, b) => sort.dir * String(a[sort.k]).localeCompare(String(b[sort.k]), undefined, { numeric: true })));
  const cols = [["id", "#"], ["title", "Title"], ["tag", "Tag"], ["author", "Author"]];
</script>

<div>
  {#if r}<p class="report">{r.notes} notes by {r.authors} authors</p>{/if}
  <table>
    <caption>All notes</caption>
    <thead><tr>{#each cols as [k, l] (k)}<th scope="col" aria-sort={sort?.k === k ? (sort.dir > 0 ? "ascending" : "descending") : "none"}><button type="button" onclick={() => (sort = { k, dir: sort?.k === k ? -sort.dir : 1 })}>{l}</button></th>{/each}</tr></thead>
    <tbody>{#each rows as n (n.id)}<tr>{#each cols as [k] (k)}<td>{String(n[k])}</td>{/each}</tr>{/each}</tbody>
  </table>
</div>
