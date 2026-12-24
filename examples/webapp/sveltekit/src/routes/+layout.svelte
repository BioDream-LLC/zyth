<script>
  import { onMount } from "svelte";
  import { app, session, post } from "#lib/app.svelte.js";
  let { children } = $props();
  onMount(() => { session().then((u) => (app.user = u), () => (app.user = null)); });
  const out = async () => { await post("/api/_signout", {}); app.user = await session(); };
</script>

<div class="app">
  <header>
    <h1>Team notes</h1>
    <nav><a href="/">Notes</a> <a href="/new/">New</a> <a href="/admin/">Admin</a></nav>
    {#if app.user}<span class="who">{app.user.name}</span><button type="button" onclick={out}>Sign out</button>{/if}
  </header>
  <main>{@render children()}</main>
  <div role="status" aria-live="polite" class="toasts">{#each app.toasts as x (x.id)}<div>{x.t}</div>{/each}</div>
</div>
