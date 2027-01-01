"""Reader for original Assetto Corsa replays (.acreplay, format version 16), for converting.

The file is memory mapped and read one car at a time, so replays of several GB are fine.
Layout (little endian, strings = u32 length + bytes), see docs/FORMAT.md for how it was checked:

  u32 version, f64 interval ms, str weather, track, layout
  u32 cars, u32 recording index, u32 frames, u32 track objects
  frames x (f16 sun angle, 2 bytes, 12 bytes per track object)
  per car: str model, driver, nation, team, skin; u32 frames, u32 wings; 20 bytes;
           frames x (256 bytes CAR + f32 x wings), 20 bytes between two frames;
           u32 laps, laps x (u32 ms, u32 valid)
  leaderboards, then the sections Custom Shaders Patch added: (str name, str data) x n,
  "__AC_SHADERS_PATCH_v1__", u32 offset of the first section, u32 1
"""
import mmap
import struct
import zlib

import numpy as np

CAR = np.dtype({
    "names": ["pos", "rot", "hub_pos", "hub_rot", "tyre_pos", "tyre_rot", "vel", "rpm", "wheel_speed", "slip_angle",
              "slip_ratio", "nd_slip", "load", "steer", "bodywork", "drivetrain", "lap_time", "last_lap", "best_lap",
              "fuel", "fuel_laps", "gear", "dirt", "damage", "gas", "brake", "lap", "status", "car_dirt", "engine",
              "boost"],
    "formats": ["3<f4", "3<f2", "(4,3)<f4", "(4,3)<f2", "(4,3)<f4", "(4,3)<f2", "3<f2", "<f2", "4<f2", "4<f2",
                "4<f2", "4<f2", "4<f2", "<f2", "<f2", "<f2", "<u4", "<u4", "<u4",
                "u1", "u1", "u1", "4u1", "5u1", "u1", "u1", "u1", "<u4", "u1", "u1", "u1"],
    "offsets": [0, 12, 20, 68, 92, 140, 164, 170, 172, 180, 188, 196, 204, 212, 214, 216, 220, 224, 228,
                232, 233, 234, 235, 239, 244, 245, 246, 248, 252, 253, 254],
    "itemsize": 256})
FOOTER = b"__AC_SHADERS_PATCH_v1__"
# weather and light, 56 bytes per frame (EXT_PERFRAME_v1)
WEATHER = np.dtype({
    "names": ["day_time", "type_current", "type_next", "temperature_ambient", "temperature_road", "wind_direction",
              "wind_speed", "transition", "humidity", "pressure", "rain_intensity", "rain_wetness", "rain_water",
              "var", "track_datetime"],
    "formats": ["<f8", "u1", "u1", "<f2", "<f2", "<f2", "<f2", "<u2", "<f2", "<f2", "<f2", "<f2", "<f4", "3<f4", "<f8"],
    "offsets": [0, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 32, 48], "itemsize": 56})
# session timers, 16 bytes per frame (EXT_PERRACEFRAME_v1)
RACE = np.dtype({"names": ["to_start", "left", "flag", "session"], "formats": ["<f4", "<f4", "u1", "u1"],
                 "offsets": [0, 4, 8, 9], "itemsize": 16})
# extra car data, 108 bytes per frame (EXT_PERCAR_v7): first 20 bytes per wheel, then the car
WHEEL = np.dtype({"names": ["squashed", "ground_type", "tyre_flags", "contact_normal", "skew"],
                  "formats": ["<f2", "u1", "u1", "2<f2", "2<f2"], "offsets": [8, 10, 11, 12, 16], "itemsize": 20})
PERCAR = np.dtype({"names": ["wheels", "car_flags", "wipers", "handbrake", "gear_shown", "clutch", "actual_gas",
                             "radius_offset"],
                   "formats": [(WHEEL, 4), "<u2", "u1", "u1", "u1", "u1", "u1", "4u1"],
                   "offsets": [0, 88, 91, 92, 93, 95, 98, 104], "itemsize": 108})


class ReplayError(Exception):
    """The file cannot be converted; the message is meant for the user."""


class AlreadyNew(ReplayError):
    """The file is a new-format replay already."""


class CarBlock:
    def __init__(self, index, model, driver, nation, team, skin, frames, wings, base):
        self.index, self.model, self.driver, self.nation, self.team, self.skin = index, model, driver, nation, team, skin
        self.frames, self.wings, self.base = frames, wings, base
        self.laps = []                       # (ms, valid)


class Replay16:
    def __init__(self, path):
        self.path = path
        self._file = open(path, "rb")
        try:
            self.buf = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError as exc:
            self._file.close()
            raise ReplayError("The file is empty.") from exc
        try:
            self._parse()
        except (struct.error, UnicodeDecodeError) as exc:
            self.close()
            raise ReplayError("The file is damaged or incomplete.") from exc
        except ReplayError:
            self.close()
            raise

    def close(self):
        try:
            self.buf.close()
        except BufferError:                  # an array still looks at the file: closed when that goes
            pass
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- parsing
    def _u32(self):
        v, = struct.unpack_from("<I", self.buf, self._p)
        self._p += 4
        return v

    def _str(self, limit=4096):
        n = self._u32()
        if n > limit or self._p + n > len(self.buf):
            raise ReplayError("This is not a replay the converter knows (unexpected text at byte %d)." % self._p)
        s = self.buf[self._p:self._p + n]
        self._p += n
        return s                             # bytes: written to the new file exactly as they were

    def _skip(self, n):
        self._p += n
        if self._p > len(self.buf):
            raise ReplayError("The file is incomplete: it ends before all data of the cars.")

    def _parse(self):
        self._p = 0
        self.version = self._u32()
        if self.version == 100:
            raise AlreadyNew("This replay has the new format already.")
        if self.version != 16:
            raise ReplayError("Replay version %d is not supported, only version 16." % self.version)
        self.interval_ms, = struct.unpack_from("<d", self.buf, self._p)
        self._p += 8
        if not 1 <= self.interval_ms <= 1000:
            raise ReplayError("The recording interval (%r ms) is not plausible." % self.interval_ms)
        self.weather, self.track, self.layout = self._str(), self._str(), self._str()
        cars, _index, self.frames, self.objects = (self._u32() for _ in range(4))
        if not 1 <= cars <= 256 or self.frames < 2:
            raise ReplayError("The replay holds no usable data (%d cars, %d frames)." % (cars, self.frames))
        self._track_at = self._p
        self._skip((4 + 12 * self.objects) * self.frames)
        self.cars = []
        for index in range(cars):
            names = [self._str() for _ in range(5)]
            frames, wings = self._u32(), self._u32()
            if frames < 2 or wings > 256:
                raise ReplayError("Car %d: %d frames and %d wings are not plausible." % (index, frames, wings))
            self._skip(20)
            car = CarBlock(index, *names, frames, wings, self._p)
            self._skip((frames - 1) * self._stride(car) + 256 + 4 * wings)
            n = self._u32()
            if n > 100_000:
                raise ReplayError("Car %d: the lap list is not plausible." % index)
            car.laps = [(self._u32(), self._u32()) for _ in range(n)]
            self.cars.append(car)
        self.sections = self._sections()

    @staticmethod
    def _stride(car):
        return 276 + 4 * car.wings

    def _sections(self):
        """[(name, data offset, size)] of the sections CSP added."""
        end = len(self.buf) - len(FOOTER) - 8
        if end < self._p or self.buf[end:end + len(FOOTER)] != FOOTER:
            return []
        p, out = struct.unpack_from("<I", self.buf, len(self.buf) - 8)[0], []
        if p < self._p:                      # the offset has 32 bits: it wraps in files over 4 GB
            p += (self._p - p + 0xFFFFFFFF) // 2 ** 32 * 2 ** 32
        while p + 8 <= end:
            n, = struct.unpack_from("<I", self.buf, p)
            name = self.buf[p + 4:p + 4 + n]
            if p + 8 + n > end:
                break
            size, = struct.unpack_from("<I", self.buf, p + 4 + n)
            at = p + 8 + n
            if at + size > end:
                break
            out.append((name.decode("latin-1"), at, size))
            p = at + size
        return out

    # ----------------------------------------------------------------- data
    def sun_angle(self):
        raw = np.ndarray((self.frames,), np.dtype("<f2"), self.buf, self._track_at, (4 + 12 * self.objects,))
        return raw.astype(np.float64)

    def car_frames(self, car):
        return np.ndarray((car.frames,), CAR, self.buf, car.base, (self._stride(car),)).copy()

    def car_wings(self, car):
        return np.ndarray((car.frames, car.wings), np.dtype("<f4"), self.buf, car.base + 256,
                          (self._stride(car), 4)).astype(np.float64)

    def section(self, name):
        for n, at, size in self.sections:
            if n == name:
                return self.buf[at:at + size]
        return None

    def table(self, name, dtype, rows):
        """A per-frame CSP section as an array, or None if it is missing or has another size."""
        data = self.section(name)
        if data is None:
            return None
        try:
            raw = zlib.decompress(data)
        except zlib.error:
            return None
        return np.frombuffer(raw, dtype) if len(raw) == rows * dtype.itemsize else None
