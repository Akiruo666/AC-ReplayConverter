# From version 16 to the new format

The new format is described at https://docs.acstuff.club/general/replay-format/ . The old one is not documented;
the field offsets come from the community ([acreplay-parser](https://github.com/abchouhan/acreplay-parser)) and were
checked on a real race (6 cars, 7107 frames).

## Checked on that race

- **Orientation**: the three angles are heading, pitch and roll in the convention of the format page. The forward axis
  follows the speed (cosine 0.9997) and the hubs stay within about 1 cm of one place in the car's space.
- **Tyre angle**: the turn of the tyre relative to its hub follows the wheel speed, with the same sign.
- **Speed** is the derivative of the position. If it is not (possible for cars seen over the network), the converter
  takes the speed from the positions.
- **`EXT_PERCAR_v7`** (108 bytes per frame): byte 93 is the gear the car shows, 95 the clutch, 98 the actual gas
  (1 + 254 × gas). The first 80 bytes are 20 per wheel: byte 8
  `squashed` (follows the wheel load, correlation 0.95), 10 the ground type (`ac.SurfaceType`: 0 grass, 1 dirt, 2 snow,
  255 other; the tyres get dirty on the same frames), 12 and 16 two numbers each. These go to the stream `ext_car`;
  without the ground type the game does not show when a car leaves the track.
- **`EXT_PERFRAME_v1`** (56 bytes): time of day, date, weather types, temperatures, wind and humidity have sensible values.
- **`EXT_PERRACEFRAME_v1`** (16 bytes): two session timers in ms and the flag.
- **Fuel** drops by the same number each lap and matches `fuel_laps` as the laps left, so it is taken as litres.

## Assumptions, to check with more replays or in the game

- In `EXT_PERCAR_v7` per wheel: byte 11 `tyre_flags` (always 0), 12 `contact_normal` (leans with the car), 16 `skew`
  (follows cornering and wheel slip); bytes 104-107 `radius_offset`. Bytes 0-7, 80-87 and 96-101 are not used.
- Light bits (bytes 88-89), wipers (91) and handbrake (92) of `EXT_PERCAR_v7`: from the community parser, all zero in the race.
- Pressure, rain and `var` in the weather block: placed by order and size; only `var[0]` was not zero.
- Engine life × 1000 / 255, turbo boost / 255, wing angle as 0 to 100.
- `status` is copied as it is.
- CSP's other sections (race configuration, session data) are passed on as `v1_section` events keyed by the FNV-1a 64 of
  their name. The format page does not say how these keys are made. `convert.py --no-sections` leaves them out: try that
  first if the game refuses a file.
- The header says CSP build 4372, the build of the example file the stream settings (steps, periods, gaps) come from.

## How rows are chosen

Per stream, `thin.keep()` takes from every row the longest step (at most 1 s, CSP's gap limit is 1.12 s) for which
everything a reader would interpolate in between stays within the tolerance; values that are held, such as the gear,
may not change in between. Wheels are stored relative to the car *as it is in the new file*, so small differences in
the car's orientation do not move the wheels. A jump of more than 5 m is stored as a cut (two rows 50 µs apart) and a
teleport event. The row on a chunk border is in both chunks.
