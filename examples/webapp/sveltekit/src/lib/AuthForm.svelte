<script>
  import { untrack } from "svelte";
  import Field from "./Field.svelte";
  import { post } from "./app.svelte.js";
  let { title, path, fields, submit, ondone } = $props();
  // (each field starts empty; the fields are fixed for the form)
  let v = $state(Object.fromEntries(untrack(() => fields).map(([k]) => [k, ""])));
  let errs = $state({});
  let err = $state("");
  let busy = $state(false);
  const send = async (e) => {
    e.preventDefault();
    busy = true;
    err = "";
    try { const j = await post(path, v); errs = {}; ondone(j.user); } catch (x) { errs = x.fields; err = x.message; } finally { busy = false; }
  };
</script>

<form onsubmit={send} aria-busy={busy || undefined} novalidate>
  <h2>{title}</h2>
  {#each fields as [k, label, type, ac] (k)}
    <Field id="f-{k}" {label} {type} autocomplete={ac} bind:value={v[k]} error={errs[k]} />
  {/each}
  <p role="alert">{err}</p>
  <button type="submit" disabled={busy}>{submit}</button>
</form>
