# aviation

Aviation weather and airspace data in plain Zyth. Needs the `geo` package beside it
(`.zyth/pkg/geo`) for shapes. `zyth test` in this folder runs the tests (invented reports, and
the clients against `net.fake` answers).

| Module | What it does |
| --- | --- |
| `aviation.metar` | METAR/SPECI text: wind, visibility, RVR, weather, clouds, temperatures, pressure, trend, remarks (the US coded ones decoded, `rmk`); ceiling and flight category (VFR, MVFR, IFR, LIFR) |
| `aviation.taf` | TAF text: validity, FM/BECMG/TEMPO/PROB periods with their times and conditions (as written and as in force, `full`), wind shear, TX/TN; a category per period |
| `aviation.awc` | aviationweather.gov's data API (METARs, TAFs, US and international SIGMETs, AIRMETs, G-AIRMETs) and the FAA's TFRs, shapes as `geo.geojson` features |

```zyth
use aviation.metar.{parse}
use aviation.awc.{metars, sigmets}

let m = parse("METAR KJFK 220551Z 32012G18KT 10SM FEW250 05/M08 A3011")?
print(m.flight_category, m.wx.wind_gust_kt)              // VFR Some(18.0)
for (r, j) in metars(ids: ["KJFK", "KDEN"], agent: "my-app/1.0 (me@example.org)")? {
    print(r.station, r.flight_category, j["fltCat"])
}
```

Both services ask for a User-Agent naming the program (`agent:`); aviationweather.gov allows 100
requests a minute. Checked live on 2026-12-22: the flight category of 747 of 747 METARs and the
periods of 612 TAFs as aviationweather.gov decodes them. Not done: TFRs live (the FAA's front
refuses Zyth's HTTPS client), OpenAIP. Airspace boundaries: `geo.shapefile` on the FAA's
Class_Airspace shapefile. Full reference: ZYTH-SPEC.md section 19.31.
