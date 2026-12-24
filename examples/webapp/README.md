# Team notes: a whole app in zyth.web.ui, and the same app in React, Next.js and SvelteKit

`app.zyth` is a small but complete app (STATUS item 197): sign-in with accounts and roles,
routes (`/`, `/new`, `/admin`, `/signup`), a form made from a struct's field rules, a list that
follows the database by itself (a live query), a search field, a sortable table, toasts, and an
admin page only admins may open. `notes.zyth` is its server half (SQLite) and `server.zyth`
serves both. The same app is written by hand, against the same server and with the same labels,
so one script (`measure.mjs`) drives and measures all of them:

- `react/app.jsx`: React 19, one file, bundled with esbuild (client rendering, history routing);
- `next/`: Next.js 16 with the App Router (a page file per route, a client `Shell` in the layout
  for the user and toasts), exported as static files (`output: "export"`, every page prerendered);
- `sveltekit/`: SvelteKit 3 with Svelte 5 runes (a `+page.svelte` per route, components in
  `src/lib`), built with adapter-static (every page prerendered).

Next.js's and SvelteKit's pages start with inline scripts that carry no nonce, which Zyth's
default Content-Security-Policy refuses; `compare.sh` serves those two with `CSP` set to allow
inline scripts (`server.zyth` reads it). Everything else is the same server.

Run the Zyth app:

    zyth build --target page app.zyth -o dist
    zyth run server.zyth            # http://127.0.0.1:8080, sign in as ann@example.com / ann-password
                                    # or admin@example.com / admin-password

Compare the two (`compare.sh` says what it needs: an npm install of react@19, react-dom@19 and
esbuild, and Playwright's playwright-core with its browsers):

    NODE_MODULES=... PLAYWRIGHT_DIR=... PLAYWRIGHT_DIR_OTHER=... CHROME=... RUNS=5 examples/webapp/compare.sh

## Results (2026-12-23)

Intel Core Ultra 9 290HX Plus under WSL2 (shared with other jobs while it ran), Chromium 151
(Chrome for Testing, headless), Firefox from Playwright 1.62; every app served by the same
`server.zyth` (no compression on the wire; the gzip sizes are computed from the files the first
page loaded). In Chromium the network is 20 Mbit/s with 40 ms round trips and the CPU 4x slower
(the throttling of `tests/web/firstload/measure.mjs`); medians of 5 runs. Firefox: one run, not
throttled (Playwright cannot throttle it). Every app passed every check of `measure.mjs` in every
run, with no page errors. Versions: React 19.3.1, Next.js 16.5.3 (Turbopack), SvelteKit 3.7.0
with Svelte 5.63.0 and Vite 8.4.5, adapter-static 4.0.2.

| | Zyth (zyth.web.ui) | React 19 | Next.js 16 | SvelteKit 3 (Svelte 5) |
|---|---|---|---|---|
| page code, lines (not counting blank and comment lines) | 62 | 190 | 218 | 203 |
| JavaScript of the first page, KB (gzip -9), files | 94.1 (30.0), 1 file | 225.6 (70.1), 1 file | 461.2 (138.6), 6 files | 99.5 (39.7), 15 files |
| chromium (throttled): sign-in form on screen, ms | 267 | 466 | 564 | 300 |
| chromium (throttled): first contentful paint, ms | 200 | 360 | 100 | 100 |
| chromium (throttled): main thread blocked over 50 ms, ms | 0 | 45 | 73 | 0 |
| chromium (throttled): filter 301 notes as you type, ms | 17.6 | 19.6 | 15.5 | 16.4 |
| chromium (throttled): another user's 300 notes all shown, ms | 484 | 663 | 585 | 527 |
| chromium (throttled): JavaScript heap at the end, MB | 3.6 | 4 | 7.1 | 7.4 |
| firefox (not throttled): sign-in form on screen, ms | 294 | 265 | 282 | 258 |
| firefox (not throttled): first contentful paint, ms | 164 | 173 | 79 | 78 |
| firefox (not throttled): filter 301 notes as you type, ms | 14 | 13 | 16 | 15 |
| firefox (not throttled): another user's 300 notes all shown, ms | 618 | 731 | 595 | 598 |

What these runs say: Next.js and SvelteKit paint first (about 100 ms) because their pages arrive
prerendered (the header is in the HTML); this Zyth build renders in the browser (`--target page`;
`--target static` or `zyth.web.ssr` would prerender it too, not measured here). Zyth has the sign-in
form usable soonest and blocks the main thread least, with the smallest JavaScript (SvelteKit's is
close in bytes but in 15 files) and the smallest heap. The live burst and filtering are within a
few tens of ms of each other; a first set of 5 runs on the same machine an hour earlier, under more
load from other jobs, had the same order for size, form and heap but the live burst at 567 / 703 /
1,078 / 627 ms, so differences under about 20% there are noise. The Zyth page grew from 81.5 KB
(2026-12-22) to 94.1 KB with features merged since (components rendered on the server, rows of
varying height, and others).

Earlier (2026-12-22, Zyth and React only): the Zyth page is a third of the size and of the code, and draws first in
about 60% of the time. Taking in a burst of live updates (300 rows arriving one change at a
time) was 1,021 ms against React's 495 ms in the first measurement (2026-12-22, same machine):
the page rebuilt its `if let Some(ns) = all.value { ... }` branch, every row with it, whenever
the value changed, and type-checked every row of each update. Since then an `if let` or `match`
arm that gets a new value for the same arm stays and only the spots that read the value run
again (its keyed `for` keeps its rows), and a live list decodes only the rows the server changed;
the Chromium number above is with those changes (Firefox is still a little behind React there,
one unthrottled run).

Lines of code are not the same work: the React, Next.js and SvelteKit versions have no component
library, so their sign-in form, field errors, live-query reader, table sorting and toasts are
written out (as a developer would without adding packages); in Zyth they are `SignIn`, `form(T)`, `live`,
`DataTable` and `toast`.

## Not done

- Next.js and SvelteKit on their own servers (rendering each request): both are measured as
  static exports served by `server.zyth`, so all four share one API and server.

- WebKit: Playwright's WebKit needs system libraries this machine does not have (libgtk-4,
  libicu 78, ...), so it was not run.
- Lighthouse scores: Lighthouse was not available offline; first contentful paint, largest
  contentful paint (`measure.mjs` records it), blocking time and bytes are measured instead.
- Phones: the CPU slowdown stands in for a cheap phone; no real device was used.
