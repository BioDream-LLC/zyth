<script>
  import Guard from "#lib/Guard.svelte";
  import Admin from "#lib/Admin.svelte";
</script>

<Guard role="admin">
  <Admin />
</Guard>
