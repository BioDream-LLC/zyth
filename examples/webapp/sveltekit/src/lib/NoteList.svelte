<script>
  import Field from "./Field.svelte";
  import { live } from "./app.svelte.js";
  let notes = $state.raw(null);
  let q = $state("");
  $effect(() => live("/api/notes", (rows) => (notes = rows)));
  const shown = $derived(notes === null ? [] : notes.filter((n) => q === "" || n.title.toLowerCase().includes(q.toLowerCase())));
</script>

{#if notes === null}
  <p class="count">loading</p>
{:else}
  <div>
    <Field id="search" label="Search" bind:value={q} />
    <p class="count">{notes.length} notes</p>
    <ul class="notes">
      {#each shown as n (n.id)}
        <li>
          <h2>{n.title}</h2>
          <p>{n.body}</p>
          <span class="meta">{n.tag} · {n.author}</span>
        </li>
      {/each}
    </ul>
  </div>
{/if}
