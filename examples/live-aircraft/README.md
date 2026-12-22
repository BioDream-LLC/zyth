# Live aircraft: server to page with zyth.net.pack

A Zyth server replays an aircraft feed to every open page over one WebSocket topic; the page
(also Zyth, built for the web) decodes each message straight into tensors, one per field. Every
aircraft here is invented (make_feed.zyth writes the feed in the shape of OpenSky's
`/states/all` answers). Drawing the aircraft is a later step (STATUS item 208).

```sh
zyth run make_feed.zyth                          # feed.jsonl: 12 snapshots of up to 2,000 aircraft
zyth build page.zyth --target web -o dist        # the page
zyth run server.zyth                             # http://127.0.0.1:8090/ (ZT_EVERY=1 for a snapshot a second)
ZT_URL=ws://127.0.0.1:8090/live zyth run client.zyth   # the same decoding, natively
```

- `server.zyth`: each snapshot becomes one delta (`e.update(ids, columns)`: what was added,
  changed or removed since the last one), encoded once and published to every subscriber of
  `/live`; a keyframe goes out every 6 snapshots (`ZT_KEY`), and a page that joins gets the last
  keyframe first. A page that stops reading has its oldest waiting messages thrown away
  (`slow: "drop_oldest"`) and catches up at the next keyframe.
- `view.zyth`: what the page and the native client share: `d.apply(m)` for each message, then
  `d.tensors()` (lat, lon, alt, heading, speed, vrate, flags, age and id).
- `page.zyth`: `net.websocket("/live")` in a page is the browser's WebSocket.

Checked by crates/zyth-cli/tests/live_aircraft.rs (natively and in headless Chromium).
