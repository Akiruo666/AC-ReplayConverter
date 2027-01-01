"""Reading new-format replays (format 2.x), used to check every file the converter has written.

Taken from the reader of AC Overtake Finder (acreplay_v2.py), which follows CSP's format page
https://docs.acstuff.club/general/replay-format/ . Independent of v2write.py on purpose: a mistake in
the writer should not be able to hide in the reader.
"""
import math
import struct
import zlib
from array import array

import zstandard

TYPES = {0: "f", 1: "d", 2: "b", 3: "B", 4: "h", 5: "H", 6: "i", 7: "I", 8: "q", 9: "Q", 10: "e"}
FLOATS = {0, 1, 10}


class V2Error(Exception):
    pass


def _decompressor():
    d = zstandard.ZstdDecompressor()
    return lambda data, size: d.decompress(data, max_output_size=size + 16)


# ------------------------------------------------------------------ low level
def _varints(d, n, p=0):
    """n LEB128 varints from d at p: (list of unsigned values, new position)."""
    out = []
    append = out.append
    for _ in range(n):
        v = s = 0
        while True:
            b = d[p]
            p += 1
            v |= (b & 0x7f) << s
            if b < 0x80:
                break
            s += 7
        append(v)
    return out, p


def _zz(v):
    return (v >> 1) ^ -(v & 1)


def _round(x):
    """Rounding half away from zero (as C's round(); Python's round() goes to even and would drift)."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def _line(a, b, dt1, dt0):
    """Integer prediction on the line through the two rows before (fixed2t, quat_s3t)."""
    if dt0 == 0:
        return a
    num = (a - b) * dt1
    return a + ((num + dt0 // 2) // dt0 if num >= 0 else -((-num + dt0 // 2) // dt0))


def _f32(vals):
    return array("f", vals).tolist()


def _as_type(vals, typ):
    """Store numbers as the field's type: floats rounded to f32 / f16, integers to their lowest bits."""
    if typ == 0:
        return _f32(vals)
    if typ == 10:
        return [struct.unpack("<e", struct.pack("<e", v))[0] for v in vals]
    if typ == 1:
        return [float(v) for v in vals]
    bits = struct.calcsize(TYPES[typ]) * 8
    mask, signed = (1 << bits) - 1, TYPES[typ].islower()
    return [((v & mask) - (1 << bits)) if signed and (v & mask) >> (bits - 1) else v & mask for v in vals]


def _delta1(comp):
    out, acc = [], 0
    for k, z in enumerate(comp):
        acc = _zz(z) if k == 0 else acc + _zz(z)
        out.append(acc)
    return out


def _delta2(comp):
    x = []
    for r, z in enumerate(comp):
        z = _zz(z)
        x.append(z if r == 0 else x[0] + z if r == 1 else 2 * x[r - 1] - x[r - 2] + z)
    return x


def _fixed2t(comp, t):
    n = []
    for r, z in enumerate(comp):
        pred = 0 if r == 0 else n[r - 1] if r == 1 else _line(n[r - 1], n[r - 2], t[r] - t[r - 1], t[r - 1] - t[r - 2])
        n.append(pred + _zz(z))
    return n


def _fixed(x):
    x *= 65536.0
    return 0 if not math.isfinite(x) else _round(min(max(x, -1e10), 1e10))


def _fixed2v(comp, t, d, s):
    """Position from the row before plus the integral of its derivative (d: f32 values per row)."""
    if not comp:
        return []
    n = [_zz(comp[0])]
    for r in range(1, len(comp)):
        dt = t[r] - t[r - 1]
        step = 0 if dt > 10_000_000 else _round(((_fixed(d[r - 1]) + _fixed(d[r])) * dt) / (2e6 * 65536 * s))
        n.append(n[r - 1] + step + _zz(comp[r]))
    return n


def _column(enc, typ, count, s, data, t, by_comp, deriv):
    """rows x count values of one column, in row order, as the field's type (see the format page)."""
    rows = len(t)
    fmt = TYPES[typ]
    size, n = struct.calcsize(fmt), rows * count
    if enc in (1, 2, 8, 12):                   # byte layouts
        if enc == 8:
            fmt, size = "e", 2
        if enc == 1:
            raw = data[:n * size]
        elif enc in (2, 8):                    # byte planes over all values
            raw = bytearray(n * size)
            for p in range(size):
                raw[p::size] = data[p * n:(p + 1) * n]
        else:                                  # byte_delta: a column per byte of a row, deltas modulo 256
            rs, raw = count * size, bytearray(n * size)
            for j in range(rs):
                acc, col = 0, bytearray(rows)
                for k, x in enumerate(data[j * rows:(j + 1) * rows]):
                    acc = x if k == 0 else (acc + x) & 255
                    col[k] = acc
                raw[j::rs] = col
        if len(raw) != n * size:
            raise V2Error("column too short")
        vals = list(struct.unpack("<%d%s" % (n, fmt), raw))
        return _as_type(vals, typ) if enc == 8 else vals
    quat = enc in (7, 14)
    k = 3 if quat else count
    v, p = _varints(data, rows * k)
    comps = [v[i * rows:(i + 1) * rows] for i in range(k)] if by_comp and rows > 1 else [v[i::k] for i in range(k)]
    if quat:
        if count != 4 or typ != 0:
            raise V2Error("quaternion encoding on a field that is not a quaternion")
        idx = [b & 3 for b in data[p:p + rows]]
        if enc == 7:
            ns, sc = [_delta1(c) for c in comps], 1 / (32767 * 1.41421356237309505)
        else:
            sc, ns = s, [[0] * rows for _ in range(3)]
            for r in range(rows):
                for i in range(3):
                    q = ns[i]
                    if r >= 2 and idx[r] == idx[r - 1] == idx[r - 2]:
                        pred = _line(q[r - 1], q[r - 2], t[r] - t[r - 1], t[r - 1] - t[r - 2])
                    else:
                        pred = 0 if r == 0 else q[r - 1]
                    q[r] = pred + _zz(comps[i][r])
        out = []
        for r in range(rows):
            three = [ns[i][r] * sc for i in range(3)]
            out += three[:idx[r]] + [math.sqrt(max(0.0, 1 - sum(x * x for x in three)))] + three[idx[r]:]
        return _as_type(out, typ)
    res = []
    for ci, comp in enumerate(comps):
        if enc in (3, 5):
            x = _delta1(comp)
        elif enc in (4, 6):
            x = _delta2(comp)
        elif enc == 9:
            x, acc = [], 0
            for r, z in enumerate(comp):
                acc = z if r == 0 else acc ^ z
                x.append(acc)
        elif enc == 10:
            a = []
            for r, z in enumerate(comp):
                z = _zz(z)
                a.append((z if r == 0 else a[0] + z if r == 1 else 2 * a[r - 1] - a[r - 2] + z) & 0xFFFF)
            x = [(y - 65536 if y >= 32768 else y) * 2 * math.pi / 65536 for y in a]
        elif enc == 11:
            x = _fixed2t(comp, t)
        elif enc == 13:
            if deriv is None:
                raise V2Error("fixed2v without its derivative")
            x = _fixed2v(comp, t, deriv[ci::count], s)
        else:
            raise V2Error("unknown encoding %d" % enc)
        if enc in (5, 6, 11, 13):
            x = [y * s for y in x]
        elif typ in FLOATS and enc != 10:
            raise V2Error("integer encoding on a float field")
        res.append(x)
    if count == 1:
        return _as_type(res[0], typ)
    return _as_type([res[ci][r] for r in range(rows) for ci in range(count)], typ)


def samples(payload, stream, wanted):
    """Times and {field name: values in row order (rows x count)} of a samples segment, for the
    fields in `wanted` (and the fields they need)."""
    rows, nf, flags, tsize = struct.unpack_from("<IHHI", payload, 0)
    if flags & ~3:
        raise V2Error("unknown samples flags %d" % flags)
    tdata = payload[12:12 + tsize]
    if flags & 1:
        (div,), p = _varints(tdata, 1)
    else:
        div, p = 1, 0
    v, _ = _varints(tdata, rows, p)
    t, acc = [], 0
    for k, z in enumerate(v):
        acc = z if k == 0 else acc + _zz(z) * div
        t.append(acc)
    q = 12 + tsize
    cols = []
    for _ in range(nf):
        enc, typ, count, ref, scale, size = struct.unpack_from("<BBBBfI", payload, q)
        cols.append((enc, typ, count, ref, scale, payload[q + 12:q + 12 + size]))
        q += 12 + size
    fields = stream["fields"]
    out = {}

    def column(i):
        name = fields[i]["name"]
        if name in out:
            return out[name]
        enc, typ, count, ref, scale, data = cols[i]
        f = fields[i]
        out[name] = None
        if typ != f["type"] or count != f["count"] or typ not in TYPES:
            return None
        deriv = None
        if enc == 13:
            deriv = column(ref - 1) if 0 < ref <= min(len(cols), len(fields)) and ref - 1 != i else None
            if deriv is None:
                return None
            deriv = _f32(deriv)
        try:
            out[name] = _column(enc, typ, count, scale, data, t, flags & 2, deriv)
        except (V2Error, struct.error, IndexError, ValueError, ZeroDivisionError):
            out[name] = None
        return out[name]

    for i in range(min(nf, len(fields))):
        if fields[i]["name"] in wanted:
            column(i)
    return t, out


# ------------------------------------------------------------------ container
def _stream_record(d, p):
    """A stream record (registry segment or trailer) at p: (stream, next position)."""
    size = struct.unpack_from("<I", d, p)[0]
    end = p + 4 + size
    key, n = struct.unpack_from("<QH", d, p + 4)
    q = p + 14
    name = bytes(d[q:q + n]).decode("utf-8", "replace")
    q += n
    domain, owner, clock, period, max_gap, row_size, nf = struct.unpack_from("<BIBIIIH", d, q)
    q += 20
    fields = []
    for _ in range(nf):
        fsize, fn = struct.unpack_from("<HH", d, q)
        fend = q + 2 + fsize
        fname = bytes(d[q + 4:q + 4 + fn]).decode("utf-8", "replace")
        typ, count, interp, tangent, encoding, scale, offset = struct.unpack_from("<BBBBBfI", d, q + 4 + fn)
        fields.append({"name": fname, "type": typ, "count": count, "interp": interp, "tangent": tangent,
                       "scale": scale, "offset": offset})
        q = fend
    if not max_gap:
        max_gap = 4 * period if period else 1_000_000
    return ({"key": key, "name": name, "domain": domain, "owner": owner, "clock": clock, "period": period,
             "max_gap": max_gap, "row_size": row_size, "fields": fields}, end)


class Container:
    """File header, chunks and trailer of a v2 replay (format 2.x)."""

    def __init__(self, buf, prefix_end=None):
        self.buf = buf
        self.unzstd = _decompressor()
        self.streams = {}
        self.chunks = []                     # (offset, seq, start µs, end µs, flags), by sequence number
        trailer = self._trailer()
        hp = trailer["header_offset"] if trailer else (prefix_end if prefix_end is not None else buf.find(b"ACRP2\0\0\0"))
        if hp < 0 or buf[hp:hp + 8] != b"ACRP2\0\0\0":
            raise V2Error("No ACRP2 file header found.")
        major, minor = struct.unpack_from("<HH", buf, hp + 8)
        if major != 2:
            raise V2Error("Replay format %d.%d is not supported (only 2.x)." % (major, minor))
        self.version = (major, minor)
        header_size = struct.unpack_from("<I", buf, hp + 36)[0]
        if trailer:
            offsets = [e[0] for e in trailer["chunks"]]
            self.streams = {s["key"]: s for s in trailer["streams"]}
        else:                                # still recording or left by a crash: walk the chunks
            offsets, p = [], hp + header_size
            while p + 48 <= len(buf) and buf[p:p + 4] == b"CHNK":
                nxt = p + struct.unpack_from("<I", buf, p + 4)[0] + struct.unpack_from("<I", buf, p + 32)[0]
                if nxt > len(buf):
                    break
                offsets.append(p)
                p = nxt
        for p in offsets:
            if buf[p:p + 4] != b"CHNK":
                continue
            hsize, seq, _nseg, t0, t1 = struct.unpack_from("<IIIQQ", buf, p + 4)
            flags = buf[p + 41]
            self.chunks.append((p, seq, t0, t1, flags))
        self.chunks.sort(key=lambda c: c[1])
        if not self.chunks:
            raise V2Error("The replay has no data chunks.")
        self.start_us = self.chunks[0][2]
        self.end_us = max(c[3] for c in self.chunks)

    def _trailer(self):
        """The decoded trailer, or None if the file has no usable one."""
        d = self.buf
        if len(d) < 16 or d[-8:] != b"ACRP2END":
            return None
        start = len(d) - struct.unpack_from("<Q", d, len(d) - 16)[0]
        if start < 0 or d[start:start + 4] != b"TRLR":
            return None
        stored, raw, crc = struct.unpack_from("<III", d, start + 4)
        body = self.unzstd(d[start + 16:start + 16 + stored], raw)
        if zlib.crc32(body) != crc:
            return None
        header_offset, _duration, n, entry = struct.unpack_from("<QQIH", body, 0)
        p = 22
        chunks = []
        for _ in range(n):
            chunks.append(struct.unpack_from("<QQQII", body, p))
            p += entry
        streams = []
        count = struct.unpack_from("<I", body, p)[0]
        p += 4
        for _ in range(count):
            st, p = _stream_record(body, p)
            streams.append(st)
        return {"header_offset": header_offset, "chunks": chunks, "streams": streams}

    def segments(self, p):
        """Segments (key, kind, count, payload) of the chunk at p; [] if its crc32 does not match."""
        b = self.buf
        hsize, _seq, nseg, _t0, _t1, stored, raw, comp, _flags, _ver, crc = struct.unpack_from("<IIIQQIIBBHI", b, p + 4)
        body = b[p + hsize:p + hsize + stored]
        if len(body) != stored or zlib.crc32(body) != crc:
            return []
        if comp == 1:
            body = self.unzstd(body, raw)
        out, q = [], 0
        for _ in range(nseg):
            if q + 24 > len(body):
                break
            key, kind, _f, count, size, _r = struct.unpack_from("<QHHIII", body, q)
            out.append((key, kind, count, body[q + 24:q + 24 + size]))
            q += 24 + size
        return out
