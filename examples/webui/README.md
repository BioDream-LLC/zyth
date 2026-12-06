# zyth.web.ui example: a page without React

`app.zyth` is a small page written with Zyth's own components (`zyth.web.ui`, spec 14.5
"Components without React"): a counter, a list of things to do (a keyed list), and a page whose
answer comes from the package's WebAssembly half (a tensor sum, through `resource`). It uses
hash routing (`router("hash")`), so any static server can serve it.

Build it (Zyth package, shared runtime, then a Vite 8 production build):

    examples/webui/build.sh
    cd examples/webui/app && npx vite preview     # or: npm run dev

Check it in headless Chromium (needs `CHROME=<chromium>` and `PLAYWRIGHT_CORE=<path to playwright-core>`):

    node examples/webui/check.cjs

The check clicks the counter (its text element stays the same element), adds three things to do,
marks one done and removes it (the other rows keep their elements), follows the hash links, asks
for two sums, uses the back button, opens a deep link (`/#/sum`) in a new page, and checks that
only the light runtime (`zyth-lite.wasm`) was fetched and that the page logged no errors.

The page's JavaScript (the component code and the shared runtime's loader) is 36 KB (13.2 KB
gzipped); the light runtime is 3.4 MB (1.16 MB gzipped), fetched when the WebAssembly half is
first needed.
