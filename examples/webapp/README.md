# Team notes: a whole app in zyth.web.ui, and the same app in React

`app.zyth` is a small but complete app (STATUS item 197): sign-in with accounts and roles,
routes (`/`, `/new`, `/admin`, `/signup`), a form made from a struct's field rules, a list that
follows the database by itself (a live query), a search field, a sortable table, toasts, and an
admin page only admins may open. `notes.zyth` is its server half (SQLite) and `server.zyth`
serves both. `react/app.jsx` is the same app written in React 19 by hand, against the same
server and with the same labels, so one script (`measure.mjs`) drives and measures both.

Run the Zyth app:

    zyth build --target page app.zyth -o dist
    zyth run server.zyth            # http://127.0.0.1:8080, sign in as ann@example.com / ann-password
                                    # or admin@example.com / admin-password

Compare the two (`compare.sh` says what it needs: an npm install of react@19, react-dom@19 and
esbuild, and Playwright's playwright-core with its browsers):

    NODE_MODULES=... PLAYWRIGHT_DIR=... PLAYWRIGHT_DIR_OTHER=... CHROME=... RUNS=5 examples/webapp/compare.sh

## Results (2026-12-22)

Intel Core Ultra 9 290HX Plus under WSL2, Chromium 151 (Chrome for Testing, headless), Firefox
from Playwright 1.62; both apps served by the same `server.zyth` (no compression on the wire;
the gzip sizes are computed). In Chromium the network is 20 Mbit/s with 40 ms round trips and the
CPU 4x slower (the throttling of `tests/web/firstload/measure.mjs`); medians of 5 runs. Firefox:
one run, not throttled (Playwright cannot throttle it). Both apps passed every check of
`measure.mjs` in every run, with no page errors.

| | Zyth (zyth.web.ui) | React 19 |
|---|---|---|
| page code, lines (not counting blank and comment lines) | 62 | 190 |
| JavaScript, KB (gzip -9) | 81.5 (25.8) | 225.6 (70.1) |
| chromium (throttled): sign-in form on screen, ms | 243 | 416 |
| chromium (throttled): first contentful paint, ms | 184 | 304 |
| chromium (throttled): main thread blocked over 50 ms, ms | 0 | 19 |
| chromium (throttled): filter 301 notes as you type, ms | 15.4 | 17.3 |
| chromium (throttled): another user's 300 notes all shown, ms | 450 | 506 |
| chromium (throttled): JavaScript heap at the end, MB | 3.5 | 5 |
| firefox (not throttled): sign-in form on screen, ms | 233 | 250 |
| firefox (not throttled): first contentful paint, ms | 134 | 135 |
| firefox (not throttled): filter 301 notes as you type, ms | 15 | 16 |
| firefox (not throttled): another user's 300 notes all shown, ms | 582 | 541 |

What the numbers say: the Zyth page is a third of the size and of the code, and draws first in
about 60% of the time. Taking in a burst of live updates (300 rows arriving one change at a
time) was 1,021 ms against React's 495 ms in the first measurement (2026-12-22, same machine):
the page rebuilt its `if let Some(ns) = all.value { ... }` branch, every row with it, whenever
the value changed, and type-checked every row of each update. Since then an `if let` or `match`
arm that gets a new value for the same arm stays and only the spots that read the value run
again (its keyed `for` keeps its rows), and a live list decodes only the rows the server changed;
the Chromium number above is with those changes (Firefox is still a little behind React there,
one unthrottled run).

Lines of code are not the same work: the React version has no component library, so its sign-in
form, field errors, live-query reader, table sorting and toasts are written out (as a React
developer would without adding packages); in Zyth they are `SignIn`, `form(T)`, `live`,
`DataTable` and `toast`.

## Not done

- Next.js and SvelteKit versions (only React 19 bundled with esbuild was built).
- WebKit: Playwright's WebKit needs system libraries this machine does not have (libgtk-4,
  libicu 78, ...), so it was not run.
- Lighthouse scores: Lighthouse was not available offline; first contentful paint, largest
  contentful paint (`measure.mjs` records it), blocking time and bytes are measured instead.
- Phones: the CPU slowdown stands in for a cheap phone; no real device was used.
