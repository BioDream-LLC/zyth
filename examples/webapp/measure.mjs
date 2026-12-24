// node measure.mjs URL [chromium|firefox|webkit]: drives the team notes app at URL (the Zyth
// build or the React build, served by server.zyth) and measures it. The same steps and
// accessible names work for both. Prints one JSON line.
// In Chromium the network is slowed to 20 Mbit/s with 40 ms round trips and the CPU 4x (as a
// cheap phone; the throttling of tests/web/firstload/measure.mjs); Firefox and WebKit have no
// such controls in Playwright, so their numbers are unthrottled.
// PLAYWRIGHT_DIR: a node_modules with playwright-core; CHROME: the Chromium; for Firefox and
// WebKit PLAYWRIGHT_DIR_OTHER may name a playwright-core whose version matches the browsers
// downloaded in ~/.cache/ms-playwright.
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const url = process.argv[2];
const which = process.argv[3] ?? "chromium";
const pw = require(`${which === "chromium" ? process.env.PLAYWRIGHT_DIR : process.env.PLAYWRIGHT_DIR_OTHER ?? process.env.PLAYWRIGHT_DIR}/playwright-core`);
const browser = await pw[which].launch(which === "chromium" ? { executablePath: process.env.CHROME || undefined, headless: true } : { headless: true });
const out = { browser: which, throttled: which === "chromium" };
const ok = [];
const check = (what, cond) => ok.push(cond ? what : `FAILED ${what}`);
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return Math.round(s[Math.floor(s.length / 2)] * 10) / 10; };

const ctx = await browser.newContext();
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
let cdp = null;
if (which === "chromium") {
  cdp = await ctx.newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  await cdp.send("Network.emulateNetworkConditions", { offline: false, latency: 40, downloadThroughput: (20e6) / 8, uploadThroughput: (20e6) / 8 / 4 });
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  await cdp.send("Performance.enable");
}
await page.addInitScript(() => {
  globalThis.__perf = { lcp: 0, long: 0 };
  new PerformanceObserver((l) => { for (const e of l.getEntries()) globalThis.__perf.lcp = e.startTime; }).observe({ type: "largest-contentful-paint", buffered: true });
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) globalThis.__perf.long += Math.max(0, e.duration - 50); }).observe({ type: "longtask", buffered: true }); } catch (_) {}
});
// 1. the first load, to the sign-in form
await page.goto(url, { waitUntil: "commit" });
await page.getByRole("button", { name: "Sign in", exact: true }).waitFor({ timeout: 60000 });
const first = await page.evaluate(() => {
  const nav = performance.getEntriesByType("navigation")[0];
  const res = performance.getEntriesByType("resource");
  const fcp = performance.getEntriesByName("first-contentful-paint")[0];
  return { ready_ms: Math.round(performance.now()), fcp_ms: fcp ? Math.round(fcp.startTime) : null, lcp_ms: Math.round(globalThis.__perf.lcp) || null, blocking_ms: Math.round(globalThis.__perf.long), bytes: (nav ? nav.transferSize : 0) + res.reduce((a, r) => a + (r.transferSize || 0), 0), js_bytes: res.filter((r) => r.name.endsWith(".js")).reduce((a, r) => a + (r.decodedBodySize || 0), 0), files: res.length + 1, js_files: res.filter((r) => new URL(r.name).pathname.endsWith(".js")).map((r) => new URL(r.name).pathname) };
});
Object.assign(out, { first_load: first });
// 2. sign in; the (empty) list
await page.getByLabel("Email").fill("ann@example.com");
await page.getByLabel("Password").fill("ann-password");
let t = Date.now();
await page.getByRole("button", { name: "Sign in", exact: true }).click();
await page.locator(".count").filter({ hasText: "notes" }).waitFor({ timeout: 30000 });
out.sign_in_to_list_ms = Date.now() - t;
check("signed in, the list is there", (await page.textContent(".count")) === "0 notes");
// 3. a note through the form (its rules first: a one-letter title is refused in the page)
await page.getByRole("link", { name: "New" }).click();
await page.getByLabel("Title").fill("A");
await page.getByLabel("Body").fill("milk, eggs");
await page.getByRole("button", { name: "Save" }).click();
check("a one-letter title is refused", (await page.getByText("at least 2 characters").count()) > 0);
await page.getByLabel("Title").fill("Groceries");
await page.getByRole("button", { name: "Save" }).click();
await page.getByText("Saved note 1").waitFor({ timeout: 10000 });
check("saved, told in a status region", true);
await page.getByRole("link", { name: "Notes" }).click();
await page.getByRole("heading", { name: "Groceries" }).waitFor({ timeout: 10000 });
check("the note is in the list", true);
// 4. 300 more notes from another browser (the admin's): the list follows by itself
const other = await browser.newContext();
const op = await other.newPage();
await op.goto(url);
await op.getByLabel("Email").fill("admin@example.com");
await op.getByLabel("Password").fill("admin-password");
await op.getByRole("button", { name: "Sign in", exact: true }).click();
await op.locator(".count").filter({ hasText: "notes" }).waitFor();
t = Date.now();
await op.evaluate(async () => {
  const s = await (await fetch("/api/_session")).json();
  for (let i = 0; i < 300; i++) await fetch("/api/add_note", { method: "POST", headers: { "content-type": "application/json", "x-csrf-token": s.csrf }, body: JSON.stringify({ n: { title: `Note ${i}`, body: `body ${i}`, tag: i % 3 ? "work" : "home" } }) });
});
await page.locator(".count").filter({ hasText: "301 notes" }).waitFor({ timeout: 30000 });
out.live_300_rows_ms = Date.now() - t;
check("another user's 300 notes reached the list by themselves", true);
// 5. updates: filtering 301 notes as one types (input to the DOM updated, median of 7)
const times = [];
for (const q of ["Note 1", "Note 2", "Groc", "Note 29", "", "Note 3", "e"]) {
  times.push(await page.evaluate(async (q) => {
    const inp = [...document.querySelectorAll("input")].find((i) => i.labels && [...i.labels].some((l) => l.textContent === "Search"));
    const t0 = performance.now();
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
    set.call(inp, q);
    inp.dispatchEvent(new Event("input", { bubbles: true }));
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
    return performance.now() - t0;
  }, q));
}
out.filter_update_ms = median(times);
check("filtering shows the matches", (await page.locator(".notes li").count()) > 100);
// 6. the admin page: refused for Ann; a sortable table for the admin
await page.getByRole("link", { name: "Admin" }).click();
// (a framework whose router loads the next page's code first shows it a moment later)
await page.getByText('This needs the role "admin"').waitFor({ timeout: 10000 }).catch(() => {});
check("the admin page is refused to Ann", (await page.getByText('This needs the role "admin"').count()) === 1);
await op.getByRole("link", { name: "Admin" }).click();
await op.getByText("301 notes by 2 authors").waitFor({ timeout: 10000 });
check("the admin sees the report", true);
t = Date.now();
await op.getByRole("button", { name: "Title" }).click();
await op.waitForFunction(() => document.querySelector("th[aria-sort=ascending]") !== null);
out.sort_ms_unthrottled = Date.now() - t;
if (cdp) {
  const m = Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map((x) => [x.name, x.value]));
  out.js_heap_mb = Math.round((m.JSHeapUsedSize / 1048576) * 10) / 10;
  out.dom_nodes = m.Nodes;
}
out.checks = ok;
out.errors = errors;
console.log(JSON.stringify(out));
await browser.close();
