"""Writing the new replay format of CSP (format 2.0): encodings, segments, chunks and trailer.

Follows https://docs.acstuff.club/general/replay-format/ . Everything here works on numpy columns.
"""
import struct
import zlib

import numpy as np
import zstandard

M64 = (1 << 64) - 1
F32, F64, I8, U8, I16, U16, I32, U32, F16 = 0, 1, 2, 3, 4, 5, 6, 7, 10
NP = {F32: "<f4", F64: "<f8", I8: "i1", U8: "u1", I16: "<i2", U16: "<u2", I32: "<i4", U32: "<u4", F16: "<f2"}
HOLD, LINEAR, SLERP, CUBIC, ANGLE, HERMITE = range(6)
SHUFFLE, DELTA1, XOR1, ANGLE16, FIXED2T, QUAT_S3T = 2, 3, 9, 10, 11, 14
SAMPLES, REGISTRY, EVENTS = 0, 1, 2
DOMAIN_CAR, DOMAIN_FRAME = 0, 2
# Build of CSP whose files were used as the example (0.3.2 preview); the format wants a number here.
CSP_VERSION = 4372


def fnv1a64(data, h=0xCBF29CE484222325):
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & M64
    return h


def stream_key(domain, owner, name):
    return fnv1a64(name.encode(), fnv1a64(struct.pack("<Q", domain | owner << 8)))


def zigzag(v):
    v = np.asarray(v, np.int64)
    return ((v << 1) ^ (v >> 63)).astype(np.uint64)


def varints(v):
    """Unsigned LEB128 of every value, back to back."""
    v = np.asarray(v, np.uint64).ravel()
    if not len(v):
        return b""
    width = int(v.max()).bit_length() + 6
    cols = max(1, width // 7)
    out = np.empty((len(v), cols), np.uint8)
    keep = np.empty((len(v), cols), bool)
    for k in range(cols):
        rest = v >> np.uint64(7 * k)
        out[:, k] = (rest & np.uint64(127)).astype(np.uint8) | np.where(rest > 127, 128, 0).astype(np.uint8)
        keep[:, k] = rest > 0 if k else True
    return out[keep].tobytes()


def line(n, t):
    """Prediction of every row from a line through the two rows before (integers, as in the format page)."""
    pred = np.zeros_like(n)
    pred[1:2] = n[0:1]
    if len(n) > 2:
        dt = np.diff(t).reshape((-1,) + (1,) * (n.ndim - 1))
        dt1, dt0 = dt[1:], dt[:-1]
        num = (n[1:-1] - n[:-2]) * dt1
        pred[2:] = n[1:-1] + np.where(num >= 0, (num + dt0 // 2) // dt0, -((-num + dt0 // 2) // dt0))
    return pred


def round_away(x):
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


class Field:
    """A field of a stream. scale: quantization step of the lossy encodings."""

    def __init__(self, name, typ, count=1, interp=HOLD, encoding=0, scale=0.0, tangent=255):
        self.name, self.type, self.count, self.interp, self.tangent = name, typ, count, interp, tangent
        self.encoding, self.scale = encoding, float(np.float32(scale))
        self.size = np.dtype(NP[typ]).itemsize

    def stored(self, x):
        """The values (rows x count) as a reader gets them back."""
        x = np.asarray(x)
        if self.encoding == FIXED2T:
            return (round_away(x / self.scale) * self.scale).astype(NP[self.type]).astype(np.float64)
        return x

    def encode(self, x, t):
        n = None
        if self.encoding == SHUFFLE:
            raw = np.ascontiguousarray(x, NP[self.type]).tobytes()
            return np.frombuffer(raw, np.uint8).reshape(-1, self.size).T.tobytes()
        if self.encoding == DELTA1:
            n = np.diff(x.astype(np.int64), axis=0, prepend=0)
        elif self.encoding == XOR1:
            n = x.astype(np.int64) & (2 ** (8 * self.size) - 1)
            n[1:] ^= n[:-1].copy()
            return varints(n.T)
        elif self.encoding == FIXED2T:
            v = round_away(x / self.scale)
            n = v - line(v, t)
        elif self.encoding == ANGLE16:
            a = round_away(x * (65536 / (2 * np.pi))) & 0xFFFF
            n = a.copy()
            n[1:] -= a[:-1]
            if len(a) > 2:
                n[2:] = a[2:] - 2 * a[1:-1] + a[:-2]
            n = ((n + 32768) & 0xFFFF) - 32768
        elif self.encoding == QUAT_S3T:
            return self._quat(x, t)
        return varints(zigzag(n).T)

    def _quat(self, q, t):
        big = np.argmax(np.abs(q), axis=1)
        q = q * np.where(q[np.arange(len(q)), big] < 0, -1.0, 1.0)[:, None]
        others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[big]
        n = round_away(np.take_along_axis(q, others, 1) / self.scale)
        pred = line(n, t)
        same = np.zeros(len(n), bool)
        same[2:] = (big[2:] == big[1:-1]) & (big[1:-1] == big[:-2])
        pred[1:] = np.where(same[1:, None], pred[1:], n[:-1])
        return varints(zigzag(n - pred).T) + big.astype(np.uint8).tobytes()


class Stream:
    def __init__(self, domain, owner, name, fields, period=30000, max_gap=1_120_000):
        self.domain, self.owner, self.name, self.fields = domain, owner, name, fields
        self.period, self.max_gap = period, max_gap
        self.key = stream_key(domain, owner, name)

    def record(self):
        fields, at, widest = b"", 0, 1
        for f in self.fields:
            at = -(-at // f.size) * f.size   # natural alignment, like a C struct
            name = f.name.encode()
            body = struct.pack("<H", len(name)) + name + struct.pack(
                "<BBBBBfI", f.type, f.count, f.interp, f.tangent, f.encoding, f.scale, at)
            fields += struct.pack("<H", len(body)) + body
            at += f.size * f.count
            widest = max(widest, f.size)
        name = self.name.encode()
        body = struct.pack("<QH", self.key, len(name)) + name + struct.pack(
            "<BIBIIIH", self.domain, self.owner, 0, self.period, self.max_gap, -(-at // widest) * widest,
            len(self.fields)) + fields
        return struct.pack("<I", len(body)) + body

    def segment(self, t, columns):
        """A samples segment: t in µs (int64), one array (rows x count) per field."""
        dt = np.diff(t)
        div = int(np.gcd.reduce(dt)) if len(dt) else 1
        times = varints([div, int(t[0])]) + varints(zigzag(dt // div))
        out = [struct.pack("<IHHI", len(t), len(self.fields), 3, len(times)), times]
        for f, x in zip(self.fields, columns):
            data = f.encode(np.asarray(x).reshape(len(t), f.count), t)
            out.append(struct.pack("<BBBBfI", f.encoding, f.type, f.count, 0, f.scale, len(data)))
            out.append(data)
        return segment(self.key, SAMPLES, len(t), b"".join(out))


def segment(key, kind, count, payload):
    return struct.pack("<QHHIII", key, kind, 0, count, len(payload), 0) + payload


def car_key(car):
    return stream_key(DOMAIN_CAR, car, "car")


def text(raw):
    return struct.pack("<H", len(raw)) + raw


def prefix(replay):
    """The start of an original replay with one empty frame: what Content Manager and old tools read."""
    def s(raw):
        return struct.pack("<I", len(raw)) + raw
    out = [struct.pack("<id", 100, replay.interval_ms), s(replay.weather), s(replay.track), s(replay.layout),
           struct.pack("<IIIIHh", len(replay.cars), 0, 1, 0, 0, -1)]
    for c in replay.cars:
        out += [s(c.model), s(c.driver), s(c.nation), s(c.team), s(c.skin), struct.pack("<II", 1, c.wings),
                bytes(276 + 4 * c.wings), struct.pack("<I", 0)]
    return b"".join(out) + struct.pack("<I", 0)


class Writer:
    """Writes a file chunk by chunk, then the trailer."""

    def __init__(self, out, head, created, streams, level=12):
        self.out, self.streams = out, streams
        self.zstd = zstandard.ZstdCompressor(level=level)
        self.header_at = len(head)
        self.chunks, self.events = [], []
        out.write(head)
        out.write(b"ACRP2\0\0\0" + struct.pack("<HHIBBHQQIII", 2, 0, 15000, 1, 0, 0, max(0, int(created)), len(head),
                                               48, CSP_VERSION, 0))
        self.at = len(head) + 48

    def chunk(self, t0, t1, segments, events, flags=0):
        """events: (key, time, type, flags, payload), sorted by time."""
        seq, segments = len(self.chunks), list(segments)
        if seq == 0 and self.streams:
            segments.insert(0, segment(1, REGISTRY, len(self.streams), b"".join(s.record() for s in self.streams)))
        if events:
            segments.append(segment(2, EVENTS, len(events), b"".join(
                struct.pack("<QQHHI", k, t, typ, fl, len(body)) + body for k, t, typ, fl, body in events)))
            self.events += [(k, t, typ, fl, seq) for k, t, typ, fl, _b in events]
        raw = b"".join(segments)
        body = self.zstd.compress(raw)
        self.out.write(b"CHNK" + struct.pack("<IIIQQIIBBHI", 48, seq, len(segments), t0, t1, len(body), len(raw), 1,
                                             flags, CSP_VERSION, zlib.crc32(body)) + body)
        self.chunks.append((self.at, t0, t1, seq, len(body)))
        self.at += 48 + len(body)

    def finish(self, duration):
        ev = self.events
        keys = sorted({e[0] for e in ev})
        index = {k: i for i, k in enumerate(keys)}

        def diffs(v):
            return varints(zigzag(np.diff(np.array(v, np.int64), prepend=0)))
        body = b"".join(
            [struct.pack("<QQIH", self.header_at, duration, len(self.chunks), 32)]
            + [struct.pack("<QQQII", *c) for c in self.chunks]
            + [struct.pack("<I", len(self.streams))] + [s.record() for s in self.streams]
            + [struct.pack("<II", len(ev), len(keys)), struct.pack("<%dQ" % len(keys), *keys),
               varints([index[e[0]] for e in ev]), diffs([e[1] for e in ev]), varints([e[2] for e in ev]),
               varints([e[3] for e in ev]), diffs([e[4] for e in ev])])
        packed = self.zstd.compress(body)
        self.out.write(b"TRLR" + struct.pack("<III", len(packed), len(body), zlib.crc32(body)) + packed
                       + struct.pack("<Q", 16 + len(packed) + 16) + b"ACRP2END")
