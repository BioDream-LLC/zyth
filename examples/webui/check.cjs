// node check.cjs: serve app/dist (examples/webui/build.sh first) and drive the page in headless
// Chromium: the counter, the list of things to do, hash links, the back button, a deep link, and
// the WebAssembly half's answer. Prints each step and "ok", or the first thing that is wrong.
// Needs CHROME=path and playwright-core (PLAYWRIGHT_CORE=path, or where node finds it).
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");
const http = require("http"), fs = require("fs"), path = require("path");
const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };
const dist = path.join(__dirname, "app/dist");
const fetched = [];
const server = http.createServer((q, r) => {
  const u = decodeURIComponent(new URL(q.url, "http://x").pathname);
  fetched.push(u);
  const f = path.join(dist, u === "/" ? "index.html" : u);
  fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); r.end(); return; } r.writeHead(200, { "content-type": types[path.extname(f)] || "application/octet-stream" }); r.end(b); });
});
const fail = (m) => { console.log("WRONG: " + m); process.exitCode = 1; throw new Error(m); };
server.listen(0, "127.0.0.1", async () => {
  const base = `http://127.0.0.1:${server.address().port}`;
  const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true });
  try {
    const p = await b.newPage();
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    // (a browser asks for /favicon.ico by itself; this app has none)
    p.on("console", (m) => { if (m.type() === "error" && !m.location().url.endsWith("/favicon.ico")) errors.push(m.text() + " " + m.location().url); });
    const text = (sel) => p.textContent(sel);
    const expect = async (sel, want) => {
      await p.waitForFunction(([s, w]) => document.querySelector(s)?.textContent === w, [sel, want], { timeout: 10000 }).catch(async () => fail(`${sel} shows "${await text(sel).catch(() => "(nothing)")}", want "${want}"`));
      console.log(`  ${sel}: ${want}`);
    };
    await p.goto(base + "/");
    console.log("home page");
    await expect("#where", "page /");
    const countEl = await p.$("#count");
    await p.click("#inc"); await p.click("#inc");
    await expect("#count", "count: 2");
    if (!(await p.evaluate((e) => e === document.querySelector("#count"), countEl))) fail("the counter's text element was made again");
    console.log("  (the same element, its text changed)");
    console.log("link to the list");
    await p.click("#to-todos");
    await expect("#where", "page /todos");
    if (!p.url().endsWith("#/todos")) fail(`address ${p.url()}`);
    for (const t of ["milk", "bread", "eggs"]) { await p.fill("#new", t); await p.click("#add"); }
    await expect("#left", "3 left");
    if ((await p.inputValue("#new")) !== "") fail("the input was not cleared");
    const second = await p.$("li:nth-child(2)");
    await p.click("li:nth-child(1) .text");
    await expect("#left", "2 left");
    if ((await p.getAttribute("li:nth-child(1)", "class")) !== "done") fail("first item not marked done");
    await p.click("li:nth-child(1) .remove");
    await expect("ul", "breadxeggsx");
    if (!(await p.evaluate((e) => e === document.querySelector("li:nth-child(1)"), second))) fail("the kept row was made again");
    console.log("  (removing the first row kept the others' elements)");
    console.log("link to the sum (the WebAssembly half)");
    await p.click("#to-sum");
    await expect("#total", "1 + ... + 100 = 5050");
    await p.click("#more");
    await expect("#total", "1 + ... + 200 = 20100");
    console.log("back button");
    await p.goBack();
    await expect("#where", "page /todos");
    console.log("deep link in a new page");
    const q = await b.newPage();
    await q.goto(base + "/#/sum");
    await q.waitForFunction(() => document.querySelector("#total")?.textContent === "1 + ... + 100 = 5050", null, { timeout: 10000 }).catch(() => fail("deep link to #/sum"));
    console.log("  #total: 1 + ... + 100 = 5050");
    const wasm = fetched.filter((u) => u.endsWith(".wasm"));
    console.log(`WebAssembly fetched: ${wasm.join(", ")}`);
    if (wasm.length !== 2 || !wasm.every((u) => u.includes("zyth-lite"))) fail("expected only the light runtime, once per page");
    if (errors.length) fail("page errors: " + errors.join("; "));
    console.log("ok");
  } catch (e) {
    if (!process.exitCode) { console.log("WRONG: " + e.message); process.exitCode = 1; }
  } finally {
    await b.close();
    server.close();
  }
});
