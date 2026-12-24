<script>
  let { id, label, type = "text", value = $bindable(""), error = "", autocomplete = undefined, oninput = undefined } = $props();
</script>

<div class="field">
  <label for={id}>{label}</label>
  <input {id} {type} bind:value {autocomplete} {oninput} aria-invalid={error ? "true" : undefined} aria-describedby={error ? `${id}-e` : undefined} />
  <span id="{id}-e" class="error">{error ?? ""}</span>
</div>
