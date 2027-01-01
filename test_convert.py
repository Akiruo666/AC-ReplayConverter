"""Checks with made-up replays: python test_convert.py"""
import math
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

import convert
import v2reader
from v16 import CAR, FOOTER, PERCAR, AlreadyNew, Replay16, ReplayError

FRAMES, DT = 1500, 0.03


def text(s):
    b = s.encode()
    return struct.pack("<I", len(b)) + b


def make_car(kind, frames=FRAMES, seed=0):
    """A car on a circle; kind: normal, absent, leaves (gone after 20 s), jumps (teleport), bad_speed."""
    t = np.arange(frames) * DT + seed
    d = np.zeros(frames, CAR)
    r, w = 200.0, 0.2 + 0.01 * seed
    d["pos"] = np.stack([r * np.cos(w * t), 5 + np.sin(t / 3), r * np.sin(w * t)], 1)
    d["vel"] = np.stack([-r * w * np.sin(w * t), np.cos(t / 3) / 3, r * w * np.cos(w * t)], 1)
    h = convert.thin.wrap(np.arctan2(-d["vel"][:, 0], d["vel"][:, 2]).astype(float))
    d["rot"] = np.stack([h, 0.02 * np.sin(t), 0.03 * np.cos(t)], 1)
    m = convert.axes(d["rot"].astype(float))
    for k, at in enumerate(((0.8, -0.1, 1.2), (-0.8, -0.1, 1.2), (0.8, -0.1, -1.2), (-0.8, -0.1, -1.2))):
        d["hub_pos"][:, k] = d["tyre_pos"][:, k] = d["pos"] + np.einsum("nij,j->ni", m, np.array(at))
        d["hub_rot"][:, k] = d["rot"]
        turn = t * 130.0
        spin = np.zeros((frames, 3, 3))
        spin[:, 0, 0] = 1
        spin[:, 1, 1] = spin[:, 2, 2] = np.cos(turn)
        spin[:, 2, 1], spin[:, 1, 2] = np.sin(turn), -np.sin(turn)
        d["tyre_rot"][:, k] = convert.angles(m @ spin)
    d["wheel_speed"], d["rpm"], d["load"] = 130, 5000 + 500 * np.sin(t)[:], 3000
    d["gear"] = 2 + (np.arange(frames) // 200) % 4
    d["gas"] = (np.arange(frames) * 3) % 256
    d["lap"] = np.arange(frames) // 700
    d["lap_time"] = (np.arange(frames) % 700) * 30
    d["last_lap"] = np.where(d["lap"] > 0, 21000 + d["lap"].astype(int), 0)
    d["fuel"] = 40
    if kind == "jumps":
        d["pos"][800:] += (300, 0, 0)
    if kind == "bad_speed":
        d["vel"] = 0
    if kind == "absent":
        d[:] = np.zeros(1, CAR)
    if kind == "leaves":
        d[670:] = np.zeros(1, CAR)
    return d


def make_replay(path, kinds, objects=0, csp=True, frames=FRAMES):
    with open(path, "wb") as f:
        f.write(struct.pack("<Id", 16, 30.0) + text("sunny") + text("track") + text("layout"))
        f.write(struct.pack("<4I", len(kinds), frames, frames, objects))
        f.write((struct.pack("<e", 20.0) + bytes(2 + 12 * objects)) * frames)
        for i, kind in enumerate(kinds):
            for s in ("model_%d" % i, "Jörg %d" % i, "BEL", "", "skin"):
                f.write(text(s))
            wings = i % 3
            f.write(struct.pack("<II", frames, wings))
            rows = np.zeros((frames, 276 + 4 * wings), np.uint8)
            rows[:, 20:276] = make_car(kind, frames, i).view(np.uint8).reshape(frames, 256)
            f.write(rows.tobytes())
            f.write(struct.pack("<I", 2) + struct.pack("<4I", 21001, 1, 21002, 0))
        if csp:
            at = f.tell()
            f.write(text("CONFIG_RACE") + text("[RACE]\n"))
            for i in range(len(kinds)):
                x = np.zeros(frames, PERCAR)
                x["clutch"], x["car_flags"], x["gear_shown"] = 200, 8, 3
                x["wheels"]["ground_type"] = 255
                x["wheels"]["ground_type"][100:125, 2] = 1      # one wheel on dirt
                z = zlib.compress(x.tobytes())
                f.write(text("EXT_PERCAR_v7:%d" % i) + struct.pack("<I", len(z)) + z)
            f.write(FOOTER + struct.pack("<II", at, 1))


def read_all(path):
    """{(car, stream): (times, {field: rows x n})} and the events, through the separate reader."""
    buf = open(path, "rb").read()
    box = v2reader.Container(buf)
    out, events = {}, []
    for chunk in box.chunks:
        for key, kind, count, payload in box.segments(chunk[0]):
            if kind == 0:
                s = box.streams[key]
                t, cols = v2reader.samples(payload, s, {f["name"] for f in s["fields"]})
                assert all(v is not None for v in cols.values()), s["name"]
                at = out.setdefault((s["domain"], s["owner"], s["name"]), ([], {n: [] for n in cols}))
                skip = sum(1 for x in t if at[0] and x <= at[0][-1])
                at[0].extend(t[skip:])
                for f in s["fields"]:
                    at[1][f["name"]] += np.array(cols[f["name"]]).reshape(len(t), -1)[skip:].tolist()
            elif kind == 2:
                q = 0
                for _ in range(count):
                    k, tm, typ, _fl, size = struct.unpack_from("<QQHHI", payload, q)
                    events.append((k, tm, typ, payload[q + 24:q + 24 + size]))
                    q += 24 + size
    return {k: (np.array(t), {n: np.array(v) for n, v in f.items()}) for k, (t, f) in out.items()}, events


def check(label, ok, detail=""):
    print("  %s %s%s" % ("ok  " if ok else "FAIL", label, "" if ok else "  (%s)" % (detail,)))
    return bool(ok)


def fails(kind, *args, **kw):
    try:
        convert.convert(*args, **kw)
    except kind as exc:
        return str(exc) or True
    return False


def run():
    good = True
    kinds = ["normal", "absent", "leaves", "jumps", "bad_speed", "normal"]
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "online é.acreplay")
        make_replay(src, kinds, objects=3)
        before = open(src, "rb").read()
        new = convert.default_target(src)
        good &= check("default name", os.path.basename(new) == "online é_v2.acreplay", new)
        r = convert.convert(src, new, workers=2)
        good &= check("much smaller", r.new_size * 8 < r.old_size, (r.old_size, r.new_size))
        good &= check("the original is untouched", open(src, "rb").read() == before)
        good &= check("notes about what is left out", any("track objects" in w for w in r.warnings), r.warnings)
        data, events = read_all(new)
        with Replay16(src) as old:
            for i, kind in enumerate(kinds):
                d = old.car_frames(old.cars[i])
                if kind == "absent":
                    good &= check("absent car has no streams", not any(k[:2] == (0, i) for k in data))
                    continue
                t, f = data[0, i, "body"]
                good &= check("%s: times go forward, no gap over 1.12 s" % kind, (np.diff(t) > 0).all() and np.diff(t).max() <= 1_120_000)
                frames = np.arange(FRAMES)[(d["pos"] != 0).any(1)]
                k = np.clip(np.searchsorted(t, frames * 30000, "right") - 1, 0, len(t) - 2)
                span = (t[k + 1] - t[k]) / 1e6
                u = ((frames * 30000 - t[k]) / 1e6 / span)[:, None]
                y = convert.thin._hermite(f["pos"][k], f["vel"][k], f["pos"][k + 1], f["vel"][k + 1], u, span[:, None])
                off = np.linalg.norm(y - d["pos"][frames], axis=1).max()
                good &= check("%s: position within 1.6 mm on every frame" % kind, off < 0.0016, off)
                gear = data[0, i, "inputs"]
                k = np.searchsorted(gear[0], frames * 30000, "right") - 1
                good &= check("%s: gear exact on every frame" % kind, (gear[1]["gear"][k, 0] == d["gear"][frames]).all())
                ext = data[0, i, "ext_car"]
                k = np.searchsorted(ext[0], frames * 30000, "right") - 1
                dirt = frames[ext[1]["ground_type"][k, 2] == 1]
                good &= check("%s: off the track on the same frames" % kind, dirt.tolist() == list(range(100, 125)), dirt)
                if kind == "leaves":
                    good &= check("leaves: no rows after that", t[-1] == 669 * 30000, t[-1])
                if kind == "jumps":
                    good &= check("jumps: two rows within 100 µs", np.diff(t).min() == 50)
                if kind == "normal":
                    q = data[0, i, "rot"][1]["quat"]
                    m = convert.to_matrix(q)
                    want = convert.axes(d["rot"][data[0, i, "rot"][0] // 30000].astype(float))
                    good &= check("normal: orientation", np.abs(m - want).max() < 1e-3, np.abs(m - want).max())
                    good &= check("normal: clutch and lights", (gear[1]["clutch"] == 200).all() and (gear[1]["car_flags"] == 8).all())
        count = {n: sum(e[2] == n for e in events) for n in (4, 5, 6, 9, 11, 16)}
        good &= check("events", count == {4: 5, 5: 1, 6: 8, 9: 1, 11: 6, 16: 1}, count)
        # files and names
        good &= check("does not overwrite by itself", fails(ReplayError, src, new))
        good &= check("refuses to replace the original", fails(ReplayError, src, src, overwrite=True))
        good &= check("recognises a converted file", fails(AlreadyNew, new, new + "2"))
        cut = os.path.join(tmp, "cut.acreplay")
        open(cut, "wb").write(before[:len(before) // 3])
        good &= check("an incomplete file is refused", fails(ReplayError, cut, cut + "2"))
        open(cut, "wb").write(b"")
        good &= check("an empty file is refused", fails(ReplayError, cut, cut + "2"))
        open(cut, "wb").write(os.urandom(5000))
        good &= check("a random file is refused", fails(ReplayError, cut, cut + "2"))
        good &= check("stopping", fails(convert.Cancelled, src, os.path.join(tmp, "x.acreplay"), workers=1, cancelled=lambda: True))
        good &= check("nothing unfinished is left", sorted(os.listdir(tmp)) == ["cut.acreplay", "online é.acreplay", "online é_v2.acreplay"],
                      os.listdir(tmp))
        plain, out = os.path.join(tmp, "plain.acreplay"), os.path.join(tmp, "other name.acreplay")
        make_replay(plain, ["normal"], csp=False, frames=2)
        good &= check("a replay without CSP data, two frames", convert.convert(plain, out).new_size > 0)
        # a damaged result is noticed
        raw = bytearray(open(new, "rb").read())
        raw[len(raw) // 3] ^= 255
        bad = os.path.join(tmp, "bad.acreplay")
        open(bad, "wb").write(raw)
        with Replay16(src) as old:
            clock = convert.Clock(old.frames, old.interval_ms)
            try:
                convert.verify(bad, old, clock, len(clock.starts) + 1)
                noticed = False
            except ReplayError:
                noticed = True
        good &= check("the check notices a damaged file", noticed)
    return good


if __name__ == "__main__":
    print("converter checks:")
    sys.exit(0 if run() else 1)
