<script>
  import AuthForm from "#lib/AuthForm.svelte";
  import { goto } from "$app/navigation";
  import { app, session } from "#lib/app.svelte.js";
</script>

<AuthForm title="Make an account" path="/auth/password/signup" submit="Make account" fields={[["name", "Name", "text", "name"], ["email", "Email", "email", "email"], ["password", "Password", "password", "new-password"]]} ondone={async () => { app.user = await session(); goto("/"); }} />
