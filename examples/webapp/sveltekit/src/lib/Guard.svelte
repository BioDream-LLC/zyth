<script>
  import AuthForm from "./AuthForm.svelte";
  import { app, session } from "./app.svelte.js";
  let { role = null, children } = $props();
</script>

{#if app.user === null}
  <AuthForm title="Sign in" path="/auth/password/signin" submit="Sign in" fields={[["email", "Email", "email", "username"], ["password", "Password", "password", "current-password"]]} ondone={async () => (app.user = await session())} />
  <p><a href="/signup/">Make an account</a></p>
{:else if app.user !== undefined}
  {#if role && !app.user.roles.includes(role)}
    <p role="alert">This needs the role "{role}".</p>
  {:else}
    {@render children()}
  {/if}
{/if}
