"""Choosing which rows of a stream to keep.

The old format has a row every 30 ms; the new one only the rows needed so that what a reader
interpolates in between stays within a tolerance. `keep()` walks through the frames, each time as far
ahead as every check allows. A check is a function (a, n) -> bool array: for rows at frames `a` and
`a + n` and nothing in between, is every frame in between good enough?
"""
import numpy as np

STEPS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 26, 33)
BLOCK = 8192


def keep(frames, stops, checks, interval_us=30000, max_step_us=1_000_000):
    """Frames to store. stops: frames that get a row in any case (sorted; first and last included)."""
    nxt = np.searchsorted(stops, np.arange(frames), "right")
    room = np.append(stops, frames)[nxt] - np.arange(frames)
    best = np.ones(frames, np.int64)
    alive = np.arange(frames)
    for n in STEPS:
        if n * interval_us > max_step_us:
            break
        alive = alive[room[alive] >= n]
        good = []
        for k in range(0, len(alive), BLOCK):
            a = alive[k:k + BLOCK]
            for check in checks:
                if not len(a):
                    break
                a = a[check(a, n)]
            good.append(a)
        alive = np.concatenate(good) if good else alive
        if not len(alive):
            break
        best[alive] = n
    rows, i, best = [], int(stops[0]), best.tolist()
    last = int(stops[-1])
    while i < last:
        rows.append(i)
        i += best[i]
    rows.append(last)
    return np.array(rows, np.int64)


def _between(a, n):
    u = np.arange(1, n) / n
    return a[:, None] + np.arange(1, n), u


def linear(x, stored, tol):
    """x, stored: frames x components; tol: a number, or an array that broadcasts to x."""
    tol = np.broadcast_to(np.asarray(tol, np.float64), x.shape)

    def check(a, n):
        i, u = _between(a, n)
        u = u[None, :, None]
        return (np.abs(stored[a][:, None] * (1 - u) + stored[a + n][:, None] * u - x[i]) <= tol[i]).all((1, 2))
    return check


def hold(x):
    """The value may not change between two rows."""
    x = x.reshape(len(x), -1)
    changes = np.concatenate([[0], np.cumsum((x[1:] != x[:-1]).any(1))])
    return lambda a, n: changes[a + n - 1] == changes[a]


def _hermite(p0, v0, p1, v1, u, span):
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * span * v0 + (3 * u2 - 2 * u3) * p1
            + (u3 - u2) * span * v1)


def hermite(x, stored, vel, tol, interval_s):
    def check(a, n):
        i, u = _between(a, n)
        y = _hermite(stored[a][:, None], vel[a][:, None], stored[a + n][:, None], vel[a + n][:, None],
                     u[None, :, None], n * interval_s)
        return (((y - x[i]) ** 2).sum(2) <= tol * tol).all(1)
    return check


def _slerp(a, b, u):
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    w = np.arccos(np.clip(np.abs(d), 0, 1))
    s = np.sin(w)
    small = s < 1e-5
    s = np.where(small, 1, s)
    return np.where(small, a * (1 - u) + b * u, (a * np.sin((1 - u) * w) + b * np.sin(u * w)) / s)


def slerp(q, tol):
    """q: unit quaternions with continuous signs; tol: radians per frame."""
    def check(a, n):
        i, u = _between(a, n)
        y = _slerp(q[a][:, None], q[a + n][:, None], u[None, :, None])
        d = np.minimum(((y - q[i]) ** 2).sum(2), ((y + q[i]) ** 2).sum(2))
        return (2 * np.sqrt(d) <= tol[i]).all(1)
    return check


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def spin(angle, turned, tol):
    """Tyre angle: between rows it follows the integrated wheel speed (`turned`), and what is missing at
    the next row (to the nearest whole turn) is spread over the turning."""
    def check(a, n):
        i, u = _between(a, n)
        by = turned[i] - turned[a][:, None]
        total = (turned[a + n] - turned[a])[:, None]
        miss = wrap(angle[a + n] - angle[a] - total[:, 0])[:, None]
        part = np.where(np.abs(total) > 0.05, by / np.where(np.abs(total) > 0.05, total, 1), u[None, :, None])
        err = np.abs(wrap(angle[i] - angle[a][:, None] - by - miss * part))
        return (err <= tol).all((1, 2)) & (np.abs(miss) < 2).all((1, 2))
    return check


# ---------------------------------------------------------------- back to every frame
def _plan(frames, rows):
    k = np.clip(np.searchsorted(rows, np.arange(frames), "right") - 1, 0, max(0, len(rows) - 2))
    a, b = rows[k], rows[np.minimum(k + 1, len(rows) - 1)]
    return a, b, np.clip((np.arange(frames) - a) / np.maximum(1, b - a), 0, 1)[:, None]


def at_frames_linear(stored, rows):
    a, b, u = _plan(len(stored), rows)
    return stored[a] * (1 - u) + stored[b] * u


def at_frames_hermite(stored, vel, rows, interval_s):
    a, b, u = _plan(len(stored), rows)
    return _hermite(stored[a], vel[a], stored[b], vel[b], u, ((b - a) * interval_s)[:, None])


def at_frames_slerp(q, rows):
    a, b, u = _plan(len(q), rows)
    return _slerp(q[a], q[b], u)
