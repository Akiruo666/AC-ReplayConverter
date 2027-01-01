"""Converting an original replay (version 16) to the new format of Custom Shaders Patch.

  python convert.py replay.acreplay [more.acreplay ...] [-o folder] [--suffix _v2] [--overwrite]

The original is only read. The new file is written under a temporary name, read back and compared with
the original, and only then gets its real name.
"""
import argparse
import math
import mmap
import multiprocessing
import os
import struct
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field

import numpy as np

import thin
import v2reader
from v16 import PERCAR, RACE, WEATHER, AlreadyNew, Replay16, ReplayError
from v2write import (ANGLE, ANGLE16, DELTA1, DOMAIN_CAR, DOMAIN_FRAME, F16, F32, F64, FIXED2T, HERMITE, HOLD, I16, I32,
                     I8, LINEAR, QUAT_S3T, SHUFFLE, SLERP, U8, U16, U32, XOR1, Field, Stream, Writer, car_key, fnv1a64,
                     prefix)

CHUNK_US = 20_000_000
CUT_US = 50                     # two rows closer than 100 µs: a jump, not movement
POS_TOL = 0.0015                # m, as CSP's own high quality
ROT_TOL = math.radians(0.05)    # the same; the rounding of the old file comes on top
JUMP_M = 5.0                    # further than this from where the speed would take the car: a jump
EV_BEGIN, EV_CONNECTED, EV_DISCONNECTED, EV_LAP, EV_SECTION, EV_IDENTITY, EV_RACE, EV_TELEPORT = 1, 4, 5, 6, 9, 11, 14, 16
CARRY_NONE, CARRY_LAST = 0x2000, 0x4000
# per-frame CSP sections: converted to streams, or left out
PER_FRAME = ("EXT_PERFRAME", "EXT_PERRACEFRAME", "EXT_PERCAR", "EXT_EXTRASTREAM")


class Cancelled(Exception):
    pass


@dataclass
class Result:
    source: str
    target: str
    old_size: int
    new_size: int
    seconds: float
    cars: int
    minutes: float
    max_position_mm: float
    max_rotation_deg: float
    warnings: list = field(default_factory=list)


def clean(x):
    return np.nan_to_num(np.asarray(x, np.float64), nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ rotations
def axes(r):
    """Rotation matrices (columns: the body's x, y and z axis) from heading, pitch and roll."""
    h, p, r = r[..., 0], r[..., 1], r[..., 2]
    fwd = np.stack([-np.sin(h) * np.cos(p), np.sin(p), np.cos(h) * np.cos(p)], -1)
    right0 = np.stack([np.cos(h), np.zeros_like(h), np.sin(h)], -1)
    up0 = np.cross(fwd, right0)
    c, s = np.cos(r)[..., None], np.sin(r)[..., None]
    return np.stack([c * right0 - s * up0, s * right0 + c * up0, fwd], -1)


def angles(m):
    """Heading, pitch and roll of rotation matrices: the inverse of axes()."""
    fwd = m[..., :, 2]
    return np.stack([np.arctan2(-fwd[..., 0], fwd[..., 2]), np.arcsin(np.clip(fwd[..., 1], -1, 1)),
                     np.arctan2(-m[..., 1, 0], m[..., 1, 1])], -1)


def to_quat(m):
    """Unit quaternions (x, y, z, w) of rotation matrices, signs continuous over the rows."""
    d = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    sq = np.stack([1 + d[0] - d[1] - d[2], 1 - d[0] + d[1] - d[2], 1 - d[0] - d[1] + d[2], 1 + d[0] + d[1] + d[2]], 1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    e, f, g = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    rows = np.stack([np.stack([sq[:, 0], e, f, a], 1), np.stack([e, sq[:, 1], g, b], 1),
                     np.stack([f, g, sq[:, 2], c], 1), np.stack([a, b, c, sq[:, 3]], 1)], 1)
    q = rows[np.arange(len(m)), np.argmax(sq, 1)]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    flip = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)
    return q * np.concatenate([[1.0], np.cumprod(flip)])[:, None]


def to_matrix(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


# ------------------------------------------------------------------ streams
def fixed(name, scale, count=1, interp=LINEAR, **kw):
    return Field(name, F32, count, interp, FIXED2T, scale, **kw)


def number(name, typ, count=1, interp=HOLD):
    return Field(name, typ, count, interp, XOR1 if interp == HOLD and typ in (U8, U16, U32) else DELTA1)


BODY = [fixed("pos", 0.001, 3, HERMITE, tangent=1), fixed("vel", 0.0125, 3)]
ROT = [Field("quat", F32, 4, SLERP, QUAT_S3T, 8.75e-5)]
WHEEL_POS = [fixed("sus_pos", 0.0005, 3), fixed("tyre_dpos", 0.0005, 3)]
WHEEL_ROT = [fixed("sus_rot", 0.0005, 3, ANGLE)]
WHEEL_SPEED = [fixed("wheel_speed", 0.05, 4)]
SPIN = [Field("spin", F32, 4, ANGLE, ANGLE16), number("lead_us", U16)]
# stream dyn:<name>: old field, step, tolerance, tolerance as a part of the value
DYN = (("rpm", 5, 15, 0), ("slip_angle", 0.02, 0.1, 0.03), ("slip_ratio", 0.005, 0.02, 0.05),
       ("nd_slip", 0.01, 0.04, 0.05), ("load", 25, 125, 0.03), ("bodywork", 0.01, 0.05, 0.03),
       ("drivetrain", 0.1, 0.5, 0), ("turbo", 0.005, 0.01, 0))
INPUTS = [fixed("steer", 0.25), number("gas", U8, 1, LINEAR), number("brake", U8, 1, LINEAR),
          number("clutch", U8, 1, LINEAR), number("gear", I8), number("status", U32), number("actions", U32),
          number("flags", U32), number("car_flags", U32), number("actual_gas_diff", I16, 1, LINEAR),
          number("handbrake", U8, 1, LINEAR), number("wipers", U8), number("gear_shown_diff", I8)]
SLOW = [number("lap_time", I32, 1, LINEAR), number("last_lap", I32), number("best_lap", I32), number("lap_count", U16),
        number("connected", U8), number("car_dirt", U8), fixed("fuel", 0.01, 1, HOLD), fixed("fuel_laps", 0.01, 1, HOLD),
        fixed("engine_life", 0.1, 1, HOLD), number("dirt", U8, 4), number("damage255", U8, 5),
        fixed("water", 0.1, 1, HOLD), fixed("virtual_km", 0.001, 4, HOLD), fixed("wear", 0.001, 4, HOLD),
        fixed("grain", 0.001, 4, HOLD), fixed("blister", 0.001, 4, HOLD), fixed("flat_spot", 0.001, 4, HOLD)]
EXT_CAR = [Field("squashed", F16, 4, LINEAR, FIXED2T, 0.0005), Field("contact_normal", F16, 8, LINEAR, FIXED2T, 0.002),
           Field("skew", F16, 8, LINEAR, FIXED2T, 0.0005), number("ground_type", U8, 4), number("tyre_flags", U8, 4),
           number("turbo_bov", U8), number("gear_label", U8, 2), number("radius_offset", U8, 4, LINEAR)]
WEATHER_FIELDS = [Field("day_time", F64, 1, LINEAR, FIXED2T, 0.001), Field("track_datetime", F64, 1, LINEAR, FIXED2T, 0.001),
                  number("type_current", U8), number("type_next", U8), number("transition", U16, 1, LINEAR)] + [
    Field(n, F16, 1, LINEAR, SHUFFLE) for n in ("temperature_ambient", "temperature_road", "wind_direction", "wind_speed",
                                                "humidity", "pressure")] + [
    Field("var", F32, 3, LINEAR, SHUFFLE), Field("rain_intensity", F16, 1, LINEAR, SHUFFLE),
    Field("rain_wetness", F16, 1, LINEAR, SHUFFLE), Field("rain_water", F32, 1, LINEAR, SHUFFLE)]


class Clock:
    """Frames, times and chunks of a replay."""

    def __init__(self, frames, interval_ms):
        self.frames, self.us = frames, int(round(interval_ms * 1000))
        self.per_chunk = max(1, int(round(CHUNK_US / self.us)))
        self.starts = list(range(0, max(1, frames - 1), self.per_chunk))
        self.end_us = (frames - 1) * self.us

    def span(self, chunk):
        t0 = self.starts[chunk] * self.us
        return t0, self.starts[chunk + 1] * self.us if chunk + 1 < len(self.starts) else self.end_us

    def chunk_of(self, t):
        return min(len(self.starts) - 1, t // (self.per_chunk * self.us))


class Builder:
    """Collects the streams of one owner, cut into chunks."""

    def __init__(self, clock, present=None, cuts=()):
        self.clock, self.streams = clock, []
        self.segments = [[] for _ in clock.starts]
        self.present = np.ones(clock.frames, bool) if present is None else present
        self.cuts = np.asarray(cuts, np.int64)             # frame k: a jump between k and k + 1
        edge = np.flatnonzero(self.present[1:] != self.present[:-1])
        self.stops = np.unique(np.concatenate([[0, clock.frames - 1], clock.starts, edge, edge + 1,
                                               self.cuts, self.cuts + 1]).astype(np.int64))

    def rows(self, checks):
        return thin.keep(self.clock.frames, self.stops, checks, self.clock.us)

    def add(self, stream, rows, columns, jumps=False):
        """columns: one array (frames x ...) per field; only `rows` are stored. jumps: hold across a cut."""
        if not self.present.any():
            return
        rows = rows[self.present[rows]]
        t = rows * self.clock.us
        if jumps and len(self.cuts):
            k = self.cuts[self.present[self.cuts] & self.present[self.cuts + 1]]
            rows, t = np.concatenate([rows, k]), np.concatenate([t, (k + 1) * self.clock.us - CUT_US])
            order = np.argsort(t, kind="stable")
            rows, t = rows[order], t[order]
        self.streams.append(stream)
        for c in range(len(self.segments)):
            # the row on the border is in both chunks, so each chunk can be used without the other
            t0, t1 = self.clock.span(c)
            a, b = np.searchsorted(t, t0), np.searchsorted(t, t1, "right")
            if b > a:
                self.segments[c].append(stream.segment(t[a:b], [x[rows[a:b]] for x in columns]))

    def add_plain(self, stream, columns, tols):
        """A stream with its own tolerance per field; None: the value is held, so every change is stored."""
        columns = [np.asarray(x).reshape(self.clock.frames, -1) for x in columns]
        held = [x for x, tol in zip(columns, tols) if tol is None]
        checks = [thin.hold(np.concatenate([x.astype(np.float64) for x in held], 1))] if held else []
        for f, x, tol in zip(stream.fields, columns, tols):
            if tol is not None:
                checks.append(thin.linear(x.astype(np.float64), f.stored(x).astype(np.float64), tol))
        rows = self.rows(checks)
        self.add(stream, rows, columns)
        return rows


def half_step(x):
    """Largest rounding error of values that were stored as 16-bit floats."""
    return np.spacing(np.abs(x).astype(np.float16)).astype(np.float64) / 2


def convert_car(path, index):
    """Everything of one car: (streams, segments per chunk, events, statistics). Runs in its own process."""
    with Replay16(path) as replay:
        car = replay.cars[index]
        clock = Clock(replay.frames, replay.interval_ms)
        d = replay.car_frames(car)
        wings = replay.car_wings(car) if car.wings else None
        extra = replay.table("EXT_PERCAR_v7:%d" % index, PERCAR, car.frames)
    n = clock.frames
    if len(d) != n:                          # cars with another length: cut, or hold the last frame
        pick = np.minimum(np.arange(n), len(d) - 1)
        d = d[pick]
        wings = wings[pick] if wings is not None else None
        extra = extra[pick] if extra is not None else None
    dt = clock.us / 1e6
    pos, vel = clean(d["pos"]), clean(d["vel"])
    present = (pos != 0).any(1)
    step = np.diff(pos, axis=0)
    off = np.linalg.norm(step - (vel[1:] + vel[:-1]) / 2 * dt, axis=1)
    both = present[1:] & present[:-1]
    cuts = np.flatnonzero((off > JUMP_M) & both)
    moving = both & (off <= JUMP_M) & (np.linalg.norm(step, axis=1) > 2 * dt)
    if moving.any() and np.median(off[moving]) > 1.0 * dt:
        # the stored speed does not belong to the movement (seen over the network): take it from the positions
        step[(off > JUMP_M) | ~both] = 0
        vel = np.concatenate([step[:1], (step[1:] + step[:-1]) / 2, step[-1:]]) / dt
    b = Builder(clock, present, cuts)

    def stream(name, fields, **kw):
        return Stream(DOMAIN_CAR, index, name, fields, **kw)

    # body: position and speed
    p, v = BODY[0].stored(pos), BODY[1].stored(vel)
    vel_tol = 0.05 + half_step(vel)
    rows = b.rows([thin.hermite(pos, p, v, POS_TOL, dt), thin.linear(vel, v, vel_tol)])
    b.add(stream("body", BODY), rows, [pos, vel], jumps=True)
    p_new = thin.at_frames_hermite(p, v, rows, dt)
    stats = {"rows": len(rows), "pos": np.zeros(1), "rot": np.zeros(1)}
    # orientation
    rot = clean(d["rot"])
    q = to_quat(axes(rot))
    rows = b.rows([thin.slerp(q, ROT_TOL + half_step(rot).sum(1))])
    b.add(stream("rot", ROT), rows, [q], jumps=True)
    q_new = thin.at_frames_slerp(q, rows)
    m = to_matrix(q_new / np.linalg.norm(q_new, axis=1, keepdims=True))
    if present.any():
        stats["pos"] = np.linalg.norm(p_new - pos, axis=1)[present]
        stats["rot"] = 2 * np.sqrt(np.minimum(((q_new - q) ** 2).sum(1), ((q_new + q) ** 2).sum(1)))[present]
    # wheels, relative to the car as it is in the new file
    hubs = axes(clean(d["hub_rot"]))
    tyres = axes(clean(d["tyre_rot"]))
    for w in range(4):
        sus = np.einsum("nji,nj->ni", m, clean(d["hub_pos"][:, w]) - p_new)
        tyre = np.einsum("nji,nj->ni", m, clean(d["tyre_pos"][:, w]) - clean(d["hub_pos"][:, w]))
        b.add_plain(stream("wheel_pos:%d" % w, WHEEL_POS), [sus, tyre], [0.003, 0.003])
        b.add_plain(stream("wheel_rot:%d" % w, WHEEL_ROT), [angles(np.einsum("nji,njk->nik", m, hubs[:, w]))],
                    [math.radians(0.15) + half_step(rot).max(1)[:, None]])
    speed = clean(d["wheel_speed"])
    rows = b.add_plain(stream("dyn", WHEEL_SPEED), [speed], [0.3 + 0.002 * np.abs(speed)])
    s_new = thin.at_frames_linear(WHEEL_SPEED[0].stored(speed), rows)
    turned = np.concatenate([np.zeros((1, 4)), np.cumsum((s_new[1:] + s_new[:-1]) / 2 * dt, 0)])
    rel = np.einsum("nwji,nwjk->nwik", hubs, tyres)
    angle = np.arctan2(rel[..., 2, 1], rel[..., 1, 1])
    b.add(stream("spin", SPIN), b.rows([thin.spin(angle, turned, 0.15)]), [angle, np.zeros(n, np.int64)])
    for name, scale, tol, part in DYN:
        x = clean(d["boost"] / 255.0 if name == "turbo" else d[name])
        x = x.reshape(n, -1)
        b.add_plain(stream("dyn:" + name, [fixed(name, scale, x.shape[1])]), [x], [tol + part * np.abs(x)])
    # inputs
    zero = np.zeros(n, np.int64)
    gas, gear = d["gas"].astype(np.int64), d["gear"].astype(np.int64)
    clutch, flags, diff, hand, wipers, shown = zero + 255, zero, zero, zero, zero, zero
    if extra is not None:
        clutch, flags = extra["clutch"].astype(np.int64), extra["car_flags"].astype(np.int64)
        hand, wipers = extra["handbrake"].astype(np.int64), extra["wipers"].astype(np.int64)
        real = extra["actual_gas"].astype(np.int64)                # 1 + 254 x gas, 0: not known
        diff = np.where(real > 0, real - 1 - np.round(gas * 254 / 255).astype(np.int64), 0)
        shown = np.where(extra["gear_shown"] > 0, extra["gear_shown"].astype(np.int64) - gear, 0)
    b.add_plain(stream("inputs", INPUTS),
                [clean(d["steer"]), gas, d["brake"], clutch, gear, d["status"], zero, zero, flags, diff, hand, wipers, shown],
                [0.5, 2, 2, 2, None, None, None, None, None, 3, 2, None, None])
    if extra is not None:
        # tyres on the ground; ground_type (0 grass, 1 dirt, 2 snow, 255 other) tells when a car leaves the track
        x = extra["wheels"]
        b.add_plain(stream("ext_car", EXT_CAR),
                    [clean(x["squashed"]), clean(x["contact_normal"]), clean(x["skew"]), x["ground_type"], x["tyre_flags"],
                     zero, np.zeros((n, 2), np.int64), extra["radius_offset"]],
                    [0.002, 0.01, 0.002, None, None, None, None, 2])
    # laps, dirt, damage
    none4 = np.zeros((n, 4))
    b.add_plain(stream("slow", SLOW),
                [d["lap_time"], d["last_lap"], d["best_lap"], d["lap"], present, d["car_dirt"], d["fuel"].astype(float),
                 d["fuel_laps"].astype(float), d["engine"] / 255.0 * 1000, d["dirt"], d["damage"], zero * 0.0,
                 none4, none4, none4, none4, none4], [20] + [None] * 16)
    if wings is not None:
        b.add_plain(stream("wings", [number("angle", U8, car.wings, LINEAR)]),
                    [np.clip(np.round(clean(wings) * 2.55), 0, 255)], [1])
    # events
    key, events = car_key(index), []
    events.append((key, 0, EV_IDENTITY, CARRY_LAST, struct.pack("<I", car.wings) + b"".join(
        struct.pack("<H", len(s)) + s for s in (car.model, car.skin, car.driver, car.nation, car.team))))
    if present[0]:
        events.append((key, 0, EV_CONNECTED, CARRY_NONE, b""))
    for k in np.flatnonzero(present[1:] != present[:-1]) + 1:
        events.append((key, int(k) * clock.us, EV_CONNECTED if present[k] else EV_DISCONNECTED, CARRY_NONE, b""))
    for k in cuts:
        events.append((key, int(k + 1) * clock.us, EV_TELEPORT, CARRY_NONE,
                       struct.pack("<fBBBB", float(np.linalg.norm(pos[k + 1] - pos[k])), 0, 0, 0, 0)))
    lap, last = d["lap"].astype(int), d["last_lap"]
    valid = {ms: ok for ms, ok in car.laps}
    for k in np.flatnonzero(np.diff(lap) == 1) + 1:
        ms = int(last[k])
        if ms:
            events.append((key, int(k) * clock.us, EV_LAP, CARRY_NONE,
                           struct.pack("<IIB3xi", ms, int(lap[k]), 1 if valid.get(ms, 1) else 0, 0)))
    for s in b.streams:
        events.append((s.key, 0, EV_BEGIN, CARRY_NONE, b""))
    return b.streams, b.segments, events, {"pos": float(stats["pos"].max()), "rot": float(stats["rot"].max()),
                                           "present": bool(present.any())}


def race_events(race, clock):
    """race_state events: where the flag changes or a timer stops following the clock."""
    timers = [race["to_start"].astype(np.float64), race["left"].astype(np.float64)]
    ms = np.arange(clock.frames) * (clock.us / 1000)
    runs, out, before = [], [], None
    for t in timers:
        with np.errstate(invalid="ignore"):
            d = np.diff(t)
        runs.append(np.append(np.isfinite(d) & (d < 0), False))
    flags = race["flag"].tolist()
    for k in range(clock.frames):
        if before is not None:
            b = before
            same = flags[k] == flags[b]
            for t, run in zip(timers, runs):
                want = t[b] - (ms[k] - ms[b] if run[b] else 0)
                same = same and (t[k] == want or abs(t[k] - want) < 200)
            if same:
                continue
        before = k
        out.append((0, k * clock.us, EV_RACE, CARRY_LAST, struct.pack(
            "<ffBBB", timers[0][k], timers[1][k], flags[k], int(race["session"][k]), int(runs[0][k]) | int(runs[1][k]) << 1)))
    return out


def session_part(replay, clock, warnings):
    """Streams and events that belong to no car."""
    b, events = Builder(clock), []
    b.add_plain(Stream(DOMAIN_FRAME, 0, "frame", [fixed("sun_angle", 0.01)], 500000), [clean(replay.sun_angle())], [0.03])
    w = replay.table("EXT_PERFRAME_v1", WEATHER, replay.frames)
    if w is not None:
        tol = {"day_time": 0.5, "track_datetime": 0.5, "transition": 300, "temperature_ambient": 0.05,
               "temperature_road": 0.05, "wind_direction": 1, "wind_speed": 0.2, "humidity": 0.005, "pressure": 0.1,
               "var": 0.01, "rain_intensity": 0.002, "rain_wetness": 0.002, "rain_water": 0.002}
        cols = [w[f.name] if f.type in (U8, U16) else clean(w[f.name]) for f in WEATHER_FIELDS]
        b.add_plain(Stream(DOMAIN_FRAME, 0, "weather", WEATHER_FIELDS, 500000), cols, [tol.get(f.name) for f in WEATHER_FIELDS])
    elif any(n.startswith("EXT_PERFRAME") for n, _a, _s in replay.sections):
        warnings.append("The weather was stored in an unknown version and is left out.")
    race = replay.table("EXT_PERRACEFRAME_v1", RACE, replay.frames)
    if race is not None:
        events += race_events(race, clock)
    events += [(s.key, 0, EV_BEGIN, CARRY_NONE, b"") for s in b.streams]
    kept = []
    for name, at, size in replay.sections:
        if not name.startswith(PER_FRAME):
            raw = name.encode("latin-1")
            kept.append((fnv1a64(raw), 0, EV_SECTION, CARRY_LAST,
                         struct.pack("<I", len(raw)) + raw + replay.buf[at:at + size]))
    names = {n.split(":")[0] for n, _a, _s in replay.sections}
    if any(n.startswith("EXT_PERCAR") for n in names) and "EXT_PERCAR_v7" not in names:
        warnings.append("Lights, clutch, off-track moments and other extra car data were stored by another CSP version and are left out.")
    if any(n.startswith("EXT_EXTRASTREAM") for n in names):
        warnings.append("Extra data of car scripts or apps is left out.")
    if replay.objects:
        warnings.append("Movement of %d loose track objects (cones and such) is left out: they stay in place." % replay.objects)
    return b, events, kept


# ------------------------------------------------------------------ whole files
def verify(path, replay, clock, chunks):
    """Reads the new file back and compares positions and laps with the original. Raises ReplayError."""
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        box = v2reader.Container(buf)
        if len(box.chunks) != chunks:
            raise ReplayError("Check failed: the new file has the wrong number of parts.")
        cars = {s["key"]: s for s in box.streams.values() if s["domain"] == 0 and s["name"] == "body"}
        originals = {s["owner"]: replay.car_frames(replay.cars[s["owner"]])["pos"] for s in cars.values()}
        look = {0, len(clock.starts) // 2, len(clock.starts) - 1}
        seen = set()
        for c, chunk in enumerate(box.chunks):
            segments = box.segments(chunk[0])           # also checks the checksum of every chunk
            if not segments:
                raise ReplayError("Check failed: part %d of the new file is damaged." % c)
            if c not in look:
                continue
            for key, kind, _count, payload in segments:
                if kind != 0 or key not in cars:
                    continue
                owner = cars[key]["owner"]
                t, fields = v2reader.samples(payload, cars[key], {"pos"})
                if fields.get("pos") is None:
                    raise ReplayError("Check failed: car %d cannot be read back." % owner)
                t = np.array(t)
                frame = np.minimum(t // clock.us, len(originals[owner]) - 1)
                off = np.abs(np.array(fields["pos"]).reshape(-1, 3) - originals[owner][frame])
                if off.max() > 0.002:
                    raise ReplayError("Check failed: car %d is not where it was in the original." % owner)
                seen.add(owner)
        return len(seen)


def default_target(source, folder=None, suffix="_v2"):
    stem, ext = os.path.splitext(os.path.basename(source))
    return os.path.join(folder or os.path.dirname(os.path.abspath(source)), stem + suffix + (ext or ".acreplay"))


def convert(source, target, overwrite=False, progress=None, cancelled=None, workers=None, sections=True):
    """Converts one file. progress(part 0..1); cancelled() -> bool stops with Cancelled."""
    began = time.time()
    source, target = os.path.abspath(source), os.path.abspath(target)
    progress, cancelled = progress or (lambda part: None), cancelled or (lambda: False)
    if os.path.exists(target):
        if os.path.samefile(source, target):
            raise ReplayError("The new file cannot replace the original: choose another name or folder.")
        if not overwrite:
            raise ReplayError("There is already a file with the new name.")
    temp = target + ".converting"
    warnings = []
    try:
        with Replay16(source) as replay:
            clock = Clock(replay.frames, replay.interval_ms)
            session, events, kept = session_part(replay, clock, warnings)
            parts, count = [None] * len(replay.cars), len(replay.cars)
            # a car takes about 3 KB of memory per frame while it is converted
            limit = max(1, int(3e9 / (3000 * clock.frames)))
            workers = min(workers or max(1, (os.cpu_count() or 2) - 1), limit, count, 12)
            if workers == 1:
                for i in range(count):
                    if cancelled():
                        raise Cancelled()
                    parts[i] = convert_car(source, i)
                    progress(0.85 * (i + 1) / count)
            else:
                # spawn: the only way on Windows, and the safe one next to a window's threads
                with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
                    jobs = {pool.submit(convert_car, source, i): i for i in range(count)}
                    left = set(jobs)
                    try:
                        while left:
                            done, left = wait(left, 0.3, FIRST_COMPLETED)
                            for job in done:
                                parts[jobs[job]] = job.result()
                            progress(0.85 * (count - len(left)) / count)
                            if cancelled():
                                raise Cancelled()
                    finally:
                        for job in left:
                            job.cancel()
            if not any(p[3]["present"] for p in parts):
                raise ReplayError("No car in this replay has any position data.")
            streams = session.streams + [s for p in parts for s in p[0]]
            events += [e for p in parts for e in p[2]]
            by_chunk = [[] for _ in clock.starts]
            for e in sorted(events, key=lambda e: e[1]):
                by_chunk[clock.chunk_of(e[1])].append(e)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(temp, "wb") as out:
                writer = Writer(out, prefix(replay), os.path.getmtime(source), streams)
                for c in range(len(clock.starts)):
                    if cancelled():
                        raise Cancelled()
                    t0, t1 = clock.span(c)
                    writer.chunk(t0, t1, session.segments[c] + [s for p in parts for s in p[1][c]], by_chunk[c])
                    progress(0.85 + 0.1 * (c + 1) / len(clock.starts))
                if kept and sections:        # the save chunk: how things were at the start
                    writer.chunk(clock.end_us, clock.end_us, [], kept, 1)
                writer.finish(clock.end_us)
            verify(temp, replay, clock, len(writer.chunks))
            old_size, minutes = len(replay.buf), clock.end_us / 6e7
        if overwrite:
            os.replace(temp, target)
        elif os.path.exists(target):         # appeared while converting
            raise ReplayError("There is already a file with the new name.")
        else:
            os.rename(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    progress(1.0)
    return Result(source, target, old_size, os.path.getsize(target), time.time() - began, count, minutes,
                  1000 * max(p[3]["pos"] for p in parts), math.degrees(max(p[3]["rot"] for p in parts)), warnings)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Converts original Assetto Corsa replays to the new format of CSP.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--folder", help="folder for the new files (default: next to the original)")
    ap.add_argument("--suffix", default="_v2", help="added to the name (default: _v2)")
    ap.add_argument("--overwrite", action="store_true", help="replace new files that exist already")
    ap.add_argument("--workers", type=int, help="cars converted at the same time")
    ap.add_argument("--no-sections", action="store_true", help="leave out CSP's session data (to find a problem in the game)")
    a = ap.parse_args(argv)
    failed = 0
    for f in a.files:
        try:
            r = convert(f, default_target(f, a.folder, a.suffix), a.overwrite, workers=a.workers, sections=not a.no_sections)
            print("%s: %.1f MB -> %.2f MB (%.1fx smaller), %.0f s" % (
                r.target, r.old_size / 1e6, r.new_size / 1e6, r.old_size / r.new_size, r.seconds))
            print("  largest difference: %.1f mm, %.2f degrees" % (r.max_position_mm, r.max_rotation_deg))
            for w in r.warnings:
                print("  note: " + w)
        except AlreadyNew as exc:
            print("%s: skipped. %s" % (f, exc))
        except (ReplayError, v2reader.V2Error, OSError) as exc:
            failed += 1
            print("%s: FAILED. %s" % (f, exc))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
