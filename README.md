# AC Replay Converter

Converts original Assetto Corsa replays (`.acreplay`, version 16) to the much smaller
[new replay format](https://docs.acstuff.club/general/replays/) of Custom Shaders Patch. It works on files only:
the game does not have to run, and the original is never changed or deleted.

**Status: first version.** A converted replay plays in the game. The new files read correctly with the example reader from
CSP's format page and with AC Overtake Finder. Keep your originals until you have played the new file in the game.

| Replay | Original | New |
|---|---|---|
| 6 cars, 3.5 minutes | 15.4 MB | 0.88 MB (18×) |
| 24 cars, 43 minutes (made by repeating the one above, without CSP's extra data) | 639 MB | 21.6 MB (30×) |

## Use

Download `ACReplayConverter.exe` (Actions → latest *Build Windows exe* → Artifacts) and start it.

1. Add replays with *Add files...*, *Add folder...* or by dropping them on the window.
2. The new name is the original name with `_v2` added. Select a file to type another name, or use *Save as...* to
   choose the name and the folder of that file.
3. Choose one folder for all new files, or leave it empty: then they go next to the originals.
4. *Convert*. Existing files are only replaced after you say so.

Every new file is read back and compared with the original before it gets its name. Playing it needs CSP
0.3.2-preview67 or newer.

Without the window: `python convert.py replay.acreplay -o folder` (`--help` for the rest).

## What changes

The new format keeps only the moments needed to draw the movement again, so it is not lossless: positions stay within
1.5 mm, orientation within about 0.1° (0.05° plus the rounding of the original).

Left out, because the old file does not say how to read it or the new format needs something the old one lacks:

- movement of loose track objects (cones and such): they stay in place
- exhaust flames, and extra data of car scripts and Lua apps
- lights, wipers, clutch, handbrake, tyre deformation and off-track moments if they were stored by a CSP version with another layout than `EXT_PERCAR_v7`

Tyre wear, contacts and driver changes were never in the old file, so they are not in the new one either.

## Development

```bash
pip install -r requirements.txt
python test_convert.py
python app.py
```

| File | Contents |
|---|---|
| `app.py` | the window |
| `convert.py` | the conversion and the check afterwards; command line |
| `v16.py` | reads original replays |
| `thin.py` | chooses which rows to keep |
| `v2write.py` | writes the new format |
| `v2reader.py` | reads it back for the check (from AC Overtake Finder) |
| `docs/FORMAT.md` | how the fields were matched, and what is still a guess |
