<script>
  import Guard from "#lib/Guard.svelte";
  import Field from "#lib/Field.svelte";
  import { post, toast } from "#lib/app.svelte.js";
  const RULES = { title: (s) => (s.length === 0 ? "required" : s.length < 2 ? "at least 2 characters" : s.length > 80 ? "at most 80 characters" : ""), body: (s) => (s.length === 0 ? "required" : s.length > 2000 ? "at most 2000 characters" : ""), tag: (s) => (s.length === 0 ? "required" : "") };
  let n = $state({ title: "", body: "", tag: "general" });
  let touched = $state({});
  let server = $state({});
  let err = $state("");
  const errs = $derived(Object.fromEntries(Object.entries(RULES).map(([k, f]) => [k, touched[k] ? f(n[k]) || server[k] : server[k]])));
  const edited = (k) => () => { touched[k] = true; server[k] = undefined; };
  const submit = async (e) => {
    e.preventDefault();
    touched = { title: true, body: true, tag: true };
    const bad = Object.keys(RULES).find((k) => RULES[k](n[k]));
    if (bad) { document.getElementById(`f-${bad}`).focus(); return; }
    try { const id = await post("/api/add_note", { n }); err = ""; toast(`Saved note ${id}`); } catch (x) { server = x.fields; err = x.message; }
  };
</script>

<Guard>
  <form onsubmit={submit} novalidate>
    <Field id="f-title" label="Title" bind:value={n.title} error={errs.title} oninput={edited("title")} />
    <Field id="f-body" label="Body" bind:value={n.body} error={errs.body} oninput={edited("body")} />
    <Field id="f-tag" label="Tag" bind:value={n.tag} error={errs.tag} oninput={edited("tag")} />
    <p role="alert">{err}</p>
    <button type="submit">Save</button>
  </form>
</Guard>
